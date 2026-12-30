# SPDX-License-Identifier: MIT
"""Zero-dependency pure-stdlib PEP 517 / PEP 660 build backend for V16's Rust extension."""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
import subprocess
import sys
import sysconfig
import tomllib
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "python" / "v16"


def _project_meta() -> tuple[str, str, str, dict[str, str]]:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = data["project"]
    scripts = proj.get("scripts", {})
    return str(proj["name"]), str(proj["version"]), str(proj.get("description", "")), scripts


def _ext_suffix() -> str:
    return sysconfig.get_config_var("EXT_SUFFIX") or ".so"


def _wheel_tag() -> str:
    maj, min_ = sys.version_info.major, sys.version_info.minor
    is_ft = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    abi = f"cp{maj}{min_}{'t' if is_ft else ''}"
    plat = sysconfig.get_platform().replace("-", "_").replace(".", "_")
    return f"cp{maj}{min_}-{abi}-{plat}"


def _cargo_build_cdylib() -> Path:
    env = os.environ.copy()
    env["PYO3_PYTHON"] = sys.executable
    subprocess.run(
        ["cargo", "build", "--release", "-p", "v16-py"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )
    target_dir = Path(env.get("CARGO_TARGET_DIR") or (REPO_ROOT / "target")) / "release"
    for cand in ("lib_v16.so", "lib_v16.dylib", "_v16.dll"):
        path = target_dir / cand
        if path.is_file():
            return path
    raise FileNotFoundError(f"Built _v16 cdylib not found in {target_dir}")


def _dist_info_files(name: str, version: str, desc: str, scripts: dict[str, str], tag: str) -> dict[str, bytes]:
    dist_info = f"{name}-{version}.dist-info"
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8") if (REPO_ROOT / "README.md").is_file() else ""
    metadata = (
        f"Metadata-Version: 2.1\n"
        f"Name: {name}\n"
        f"Version: {version}\n"
        f"Summary: {desc}\n"
        f"Requires-Python: >=3.15\n"
        f"License: MIT\n"
        f"\n{readme}"
    )
    wheel = (
        f"Wheel-Version: 1.0\n"
        f"Generator: v16-pep517\n"
        f"Root-Is-Purelib: false\n"
        f"Tag: {tag}\n"
    )
    out = {
        f"{dist_info}/METADATA": metadata.encode("utf-8"),
        f"{dist_info}/WHEEL": wheel.encode("utf-8"),
    }
    if scripts:
        lines = ["[console_scripts]"] + [f"{k} = {v}" for k, v in sorted(scripts.items())]
        out[f"{dist_info}/entry_points.txt"] = ("\n".join(lines) + "\n").encode("utf-8")
    return out


def _record_line(rel: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"{rel},sha256={digest},{len(data)}"


def _write_wheel(wheel_path: Path, entries: dict[str, bytes], dist_info: str) -> None:
    record_rows: list[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, data in sorted(entries.items()):
            zf.writestr(rel, data)
            record_rows.append(_record_line(rel, data))
        rec_name = f"{dist_info}/RECORD"
        record_rows.append(f"{rec_name},,")
        zf.writestr(rec_name, ("\n".join(record_rows) + "\n").encode("utf-8"))


def get_requires_for_build_wheel(config_settings: dict[str, Any] | None = None) -> list[str]:
    del config_settings
    return []


def get_requires_for_build_editable(config_settings: dict[str, Any] | None = None) -> list[str]:
    del config_settings
    return []


def prepare_metadata_for_build_wheel(metadata_directory: str, config_settings: dict[str, Any] | None = None) -> str:
    del config_settings
    name, version, desc, scripts = _project_meta()
    dist_info = f"{name}-{version}.dist-info"
    files = _dist_info_files(name, version, desc, scripts, _wheel_tag())
    out_dir = Path(metadata_directory) / dist_info
    out_dir.mkdir(parents=True, exist_ok=True)
    for rel, data in files.items():
        (Path(metadata_directory) / rel).write_bytes(data)
    return dist_info


def prepare_metadata_for_build_editable(metadata_directory: str, config_settings: dict[str, Any] | None = None) -> str:
    return prepare_metadata_for_build_wheel(metadata_directory, config_settings)


def build_wheel(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    del config_settings, metadata_directory
    name, version, desc, scripts = _project_meta()
    tag = _wheel_tag()
    dist_info = f"{name}-{version}.dist-info"
    cdylib = _cargo_build_cdylib()
    entries = _dist_info_files(name, version, desc, scripts, tag)
    for py_file in sorted(PKG_SRC.rglob("*.py")):
        rel = f"v16/{py_file.relative_to(PKG_SRC).as_posix()}"
        entries[rel] = py_file.read_bytes()
    entries[f"v16/_v16{_ext_suffix()}"] = cdylib.read_bytes()
    wheel_name = f"{name}-{version}-{tag}.whl"
    _write_wheel(Path(wheel_directory) / wheel_name, entries, dist_info)
    return wheel_name


def build_editable(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    del config_settings, metadata_directory
    name, version, desc, scripts = _project_meta()
    tag = _wheel_tag()
    dist_info = f"{name}-{version}.dist-info"
    cdylib = _cargo_build_cdylib()
    shutil.copy2(cdylib, PKG_SRC / f"_v16{_ext_suffix()}")
    entries = _dist_info_files(name, version, desc, scripts, tag)
    entries[f"{name}.pth"] = (str(REPO_ROOT / "python") + "\n").encode("utf-8")
    wheel_name = f"{name}-{version}-{tag}.whl"
    _write_wheel(Path(wheel_directory) / wheel_name, entries, dist_info)
    return wheel_name
