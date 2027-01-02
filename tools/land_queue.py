# SPDX-License-Identifier: MIT
"""Single-writer serial rebase, base-authority diff audit, and PR gate runner for V16 worktrees.

Interface contract:
  - Serializes all candidate worktrees of a repository through one exclusive POSIX flock
    in <git-common-dir>/v16_land_queue.lock so bare-metal CI99 timing gates never contend.
  - Enforces batch_size = 1 linear history: fetches <remote>/<base> into its canonical tracking
    ref, resolves an immutable base commit SHA, rebases one clean non-main feature branch onto
    that SHA (restoring the pre-rebase SHA on conflict), and evaluates <base_sha>:tools/repo_guard.py.
  - Preserves V16's PR-only boundary: blocks refs/heads/main, waives ONLY [trusted-files] label
    notices under --allow-trusted-governance, forbids --push-pr with skipped/custom gates, and
    verifies post-gate SHA immutability before pushing.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
import shlex
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_FILENAME = "v16_land_queue.lock"
LOCK_BUSY_EXIT_CODE = 75
IN_PROGRESS_MARKERS = ("rebase-merge", "rebase-apply", "MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "BISECT_LOG")


class LandQueueError(RuntimeError):
    """Raised when a candidate worktree fails preflight, rebase, governance, gate, or PR steps."""


@dataclass(frozen=True)
class QueueLockToken:
    """Proof token proving the caller holds the repository-wide exclusive landing lock."""

    common_git_dir: Path
    lock_path: Path


@dataclass(frozen=True)
class LandResult:
    """Outcome summary for a single processed worktree."""

    worktree: str
    branch: str
    base_sha: str
    head_sha: str
    pushed: bool
    pending_audit: bool = False


def _is_system_tmp(path_str: str) -> bool:
    rp = os.path.realpath(path_str)
    sep = os.path.sep
    return any(rp == root or rp.startswith(root + sep) for root in (f"{sep}tmp", f"{sep}private{sep}tmp"))


def _scratch_root(repo_root: Path = REPO_ROOT) -> Path:
    env_tmp = os.environ.get("TMPDIR", "").strip()
    base = Path(env_tmp).resolve() if (env_tmp and not _is_system_tmp(env_tmp)) else (repo_root / "target" / "tmp").resolve()
    base.mkdir(parents=True, exist_ok=True)
    return base


def _git_run(cwd: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(cwd), *args], env=env, capture_output=True, text=True, check=False)


def _git_capture(cwd: Path, *args: str, env: dict[str, str] | None = None) -> str:
    proc = _git_run(cwd, *args, env=env)
    if proc.returncode != 0:
        raise LandQueueError(f"git {' '.join(args)} failed in {cwd}: {(proc.stderr or proc.stdout).strip()}")
    return proc.stdout.strip()


def _git_capture_bytes(cwd: Path, *args: str, env: dict[str, str] | None = None) -> bytes:
    proc = subprocess.run(["git", "-C", str(cwd), *args], env=env, capture_output=True, check=False)
    if proc.returncode != 0:
        raise LandQueueError(f"git {' '.join(args)} failed in {cwd}: {proc.stderr.decode('utf-8', 'replace').strip()}")
    return proc.stdout


def _common_git_dir(cwd: Path) -> Path:
    path = Path(_git_capture(cwd, "rev-parse", "--git-common-dir"))
    return path.resolve() if path.is_absolute() else (cwd / path).resolve()


def _ensure_no_in_progress_git_op(wt: Path, git_env: dict[str, str] | None = None) -> None:
    for marker in IN_PROGRESS_MARKERS:
        raw = _git_capture(wt, "rev-parse", "--git-path", marker, env=git_env)
        mpath = Path(raw) if Path(raw).is_absolute() else (wt / raw)
        if mpath.exists():
            raise LandQueueError(f"[git-op-in-progress] active git state marker {marker!r} exists in {wt}")


@contextmanager
def acquire_queue_lock(cwd: Path, *, non_blocking: bool = False) -> Iterator[QueueLockToken]:
    """Acquire the repository-wide exclusive single-writer landing lock."""
    common_dir = _common_git_dir(cwd)
    lock_path = common_dir / LOCK_FILENAME
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.is_symlink():
        raise LandQueueError(f"[lock-symlink-rejected] refusing symlink lock file: {lock_path}")
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise LandQueueError(f"[lock-symlink-rejected] refusing symlink lock file: {lock_path}") from exc
        raise
    acquired = False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | (fcntl.LOCK_NB if non_blocking else 0))
            acquired = True
        except BlockingIOError as exc:
            raise BlockingIOError(f"landing queue lock busy: {lock_path}") from exc
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f"pid={os.getpid()}\n".encode("utf-8"))
        yield QueueLockToken(common_git_dir=common_dir, lock_path=lock_path)
    finally:
        try:
            if acquired:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _check_base_authority_diff(
    wt: Path,
    base_sha: str,
    head_sha: str,
    *,
    allow_trusted_governance: bool,
    scratch: Path,
    git_env: dict[str, str] | None = None,
    pr_number: int | None = None,
    council_outcome_head: str | None = None,
    consumer_merged_sha: str | None = None,
) -> dict[str, object]:
    if _git_capture(wt, "cat-file", "-t", f"{base_sha}:tools/repo_guard.py", env=git_env) != "blob":
        raise LandQueueError(f"base {base_sha[:12]}:tools/repo_guard.py is not a regular blob")
    guard_bytes = _git_capture_bytes(wt, "cat-file", "blob", f"{base_sha}:tools/repo_guard.py", env=git_env)
    clean_env = dict(git_env if git_env is not None else os.environ)
    clean_env.pop("PYTHONPATH", None)
    clean_env.pop("PYTHONSTARTUP", None)
    clean_env["TMPDIR"] = str(scratch)
    approval = "approved" if allow_trusted_governance else "unapproved"
    stage2_requested = pr_number is not None or council_outcome_head is not None or consumer_merged_sha is not None
    supports_stage2 = b"--council-outcome" in guard_bytes
    supports_cm = b"--consumer-merged-sha" in guard_bytes
    if stage2_requested and not supports_stage2:
        raise LandQueueError(
            f"[base-guard-too-old] base {base_sha[:12]}:tools/repo_guard.py lacks --council-outcome for Stage-2 check"
        )
    if consumer_merged_sha is not None and not supports_cm:
        raise LandQueueError(
            f"[base-guard-too-old] base {base_sha[:12]}:tools/repo_guard.py lacks --consumer-merged-sha"
        )
    resolved_cm = consumer_merged_sha
    if resolved_cm is None and supports_cm:
        br = _git_run(wt, "show", f"{base_sha}:bench/ratchet.json", env=git_env)
        hr = _git_run(wt, "show", f"{head_sha}:bench/ratchet.json", env=git_env)
        if br.returncode == 0 and hr.returncode == 0:
            try:
                bj, hj = json.loads(br.stdout), json.loads(hr.stdout)
            except json.JSONDecodeError:
                bj, hj = {}, {}
            bg = bj.get("sloc_council") if isinstance(bj, dict) else None
            c_pr = bg.get("consumer_pr") if isinstance(bg, dict) else None
            if isinstance(hj, dict) and hj.get("sloc_council") is None and type(c_pr) is int and c_pr > 0:
                try:
                    gh_p = subprocess.run(
                        ["gh", "pr", "view", str(c_pr), "--json", "state,mergedAt,mergeCommit"],
                        cwd=str(wt), env=clean_env, capture_output=True, text=True, check=False,
                    )
                except OSError:
                    gh_p = None
                if gh_p is not None and gh_p.returncode == 0:
                    try:
                        meta = json.loads(gh_p.stdout)
                    except json.JSONDecodeError:
                        meta = {}
                    if isinstance(meta, dict):
                        state = meta.get("state")
                        merged_at = meta.get("mergedAt")
                        mc = meta.get("mergeCommit")
                        oid = mc.get("oid") if isinstance(mc, dict) else None
                        if state == "MERGED" and isinstance(merged_at, str) and merged_at:
                            if isinstance(oid, str) and oid:
                                resolved_cm = oid
                        elif state in ("OPEN", "CLOSED") and not merged_at:
                            resolved_cm = "unmerged"
    outcome_ok = bool(council_outcome_head) and head_sha == council_outcome_head
    outcome_arg = "approved" if outcome_ok else "unapproved"
    with tempfile.TemporaryDirectory(prefix="v16_base_guard_", dir=str(scratch)) as tmp_dir:
        guard_file = Path(tmp_dir) / "repo_guard.py"
        guard_file.write_bytes(guard_bytes)
        cmd = [
            sys.executable, "-I", str(guard_file), "--git-dir", str(wt), "--check-diff",
            "--base", base_sha, "--head", head_sha, "--trusted-governance", approval,
        ]
        if supports_stage2:
            cmd.extend(["--council-outcome", outcome_arg])
        if pr_number is not None:
            cmd.extend(["--pr-number", str(pr_number)])
        if resolved_cm is not None and supports_cm:
            cmd.extend(["--consumer-merged-sha", resolved_cm])
        cmd.append("--json")
        proc = subprocess.run(cmd, env=clean_env, capture_output=True, text=True, check=False)
    if proc.returncode not in (0, 1) or not proc.stdout.strip():
        raise LandQueueError(f"check BASE repo_guard version (rc={proc.returncode}): {proc.stderr.strip()}")
    try:
        report = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise LandQueueError(f"base-authority repo_guard emitted invalid JSON: {exc}") from exc
    if (
        not isinstance(report, dict)
        or report.get("trusted_governance") != approval
        or report.get("ok") is not (proc.returncode == 0)
        or not isinstance(report.get("violations"), list)
        or report["ok"] != (report["violations"] == [])
    ):
        raise LandQueueError(f"incompatible BASE repo_guard report (rc={proc.returncode}): {report!r}")
    if not report["ok"]:
        err = LandQueueError(f"[base-authority-governance] {wt} failed diff guard against {base_sha[:12]}: {report['violations']}")
        err.violations = list(report["violations"])  # type: ignore[attr-defined]
        raise err
    return report


def _default_gate_commands(skip_bench: bool, skip_wheel: bool) -> list[list[str]]:
    pr_cmd = [sys.executable, "tools/gate.py", "--lane", "pr"] + (["--skip-bench"] if skip_bench else [])
    return [pr_cmd] + ([] if skip_wheel else [[sys.executable, "tools/gate.py", "--lane", "wheel"]])


def _lease_store(common_git_dir: Path) -> Path:
    return common_git_dir / "v16_land_queue_leases.json"


def _load_leases(common_git_dir: Path) -> dict[str, dict[str, str]]:
    p = _lease_store(common_git_dir)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_lease(common_git_dir: Path, key: str, entry: dict[str, str] | None) -> None:
    data = _load_leases(common_git_dir)
    if entry is None:
        data.pop(key, None)
    else:
        data[key] = entry
    _lease_store(common_git_dir).write_text(json.dumps(data, sort_keys=True), encoding="utf-8")


def land_one_worktree(
    wt: Path,
    *,
    lock_token: QueueLockToken,
    remote: str = "origin",
    base_branch: str = "main",
    fetch: bool = True,
    allow_trusted_governance: bool = False,
    pr_number: int | None = None,
    council_outcome_head: str | None = None,
    consumer_merged_sha: str | None = None,
    push_for_audit: bool = False,
    gate_commands: list[list[str]] | None = None,
    is_custom_or_skipped_gate: bool = False,
    push_pr: bool = False,
    scratch: Path | None = None,
    git_env: dict[str, str] | None = None,
) -> LandResult:
    """Rebase, governance-check, and verify a single candidate worktree (batch_size = 1)."""
    wt = wt.resolve()
    if push_pr and push_for_audit:
        raise LandQueueError("[conflicting-push-flags] --push-pr and --push-for-audit are mutually exclusive")
    if push_pr and is_custom_or_skipped_gate:
        raise LandQueueError("[unsafe-publish-flags] --push-pr forbids --skip-bench, --skip-wheel, or --gate-cmd")
    if _common_git_dir(wt) != lock_token.common_git_dir:
        raise LandQueueError(f"[mixed-repositories] {wt} does not share locked git dir {lock_token.common_git_dir}")
    _ensure_no_in_progress_git_op(wt, git_env)

    sym = _git_run(wt, "symbolic-ref", "--quiet", "HEAD", env=git_env)
    full_ref = sym.stdout.strip()
    if sym.returncode != 0 or not full_ref.startswith("refs/heads/"):
        raise LandQueueError(f"[detached-head] candidate worktree {wt} must be on a local branch")
    branch = full_ref.removeprefix("refs/heads/")
    if full_ref in {"refs/heads/main", f"refs/heads/{base_branch}"}:
        raise LandQueueError(f"[main-branch-blocked] refusing protected branch {branch!r}; use a PR branch")

    dirty = _git_capture(wt, "status", "--porcelain", "--untracked-files=all", env=git_env)
    if dirty:
        raise LandQueueError(f"[dirty-worktree] uncommitted or untracked files present in {wt}:\n{dirty}")

    orig_sha = _git_capture(wt, "rev-parse", "--verify", "HEAD^{commit}", env=git_env)
    lease_key = f"{remote}:{branch}"
    expected_remote_tip = ""
    remote_authorized = False
    any_push = push_pr or push_for_audit
    if any_push or fetch:
        ls_rem = _git_run(wt, "ls-remote", "--heads", remote, f"refs/heads/{branch}", env=git_env)
        if ls_rem.returncode != 0:
            if any_push:
                raise LandQueueError(f"git ls-remote failed for {remote}/{branch}: {ls_rem.stderr.strip()}")
        else:
            rem_tips = [ln.split()[0] for ln in ls_rem.stdout.splitlines() if ln.strip()]
            expected_remote_tip = rem_tips[0] if rem_tips else ""
            if not expected_remote_tip:
                remote_authorized = True
            elif _git_run(wt, "merge-base", "--is-ancestor", expected_remote_tip, orig_sha, env=git_env).returncode == 0:
                remote_authorized = True
            else:
                saved = _load_leases(lock_token.common_git_dir).get(lease_key) or {}
                if (
                    saved.get("remote_tip") == expected_remote_tip
                    and saved.get("rebased_sha")
                    and _git_run(wt, "merge-base", "--is-ancestor", saved["rebased_sha"], orig_sha, env=git_env).returncode == 0
                ):
                    remote_authorized = True
            if any_push and not remote_authorized:
                flag_name = "--push-pr" if push_pr else "--push-for-audit"
                raise LandQueueError(
                    f"[remote-branch-ahead] {remote}/{branch} ({expected_remote_tip[:12]}) is not an ancestor of "
                    f"local HEAD ({orig_sha[:12]}); integrate remote commits before {flag_name}"
                )
    tracking_ref = f"refs/remotes/{remote}/{base_branch}"
    if fetch:
        _git_capture(wt, "fetch", "--no-tags", remote, f"+refs/heads/{base_branch}:{tracking_ref}", env=git_env)
    base_sha = _git_capture(wt, "rev-parse", "--verify", f"{tracking_ref}^{{commit}}", env=git_env)

    rb = _git_run(wt, "-c", "rebase.autoStash=false", "rebase", "--no-autostash", base_sha, env=git_env)
    if rb.returncode != 0:
        ab = _git_run(wt, "rebase", "--abort", env=git_env)
        r_ref = _git_run(wt, "symbolic-ref", "--quiet", "HEAD", env=git_env).stdout.strip()
        r_sha = _git_run(wt, "rev-parse", "--verify", "HEAD^{commit}", env=git_env).stdout.strip()
        detail = (rb.stderr or rb.stdout).strip()
        if ab.returncode != 0 or r_ref != full_ref or r_sha != orig_sha:
            raise LandQueueError(
                f"[rebase-abort-incomplete] rebase onto {base_sha[:12]} failed ({detail}); abort rc={ab.returncode}"
            )
        raise LandQueueError(f"[rebase-failed] failed rebasing {branch} onto {base_sha[:12]} (restored {orig_sha[:12]}): {detail}")

    rebased_sha = _git_capture(wt, "rev-parse", "--verify", "HEAD^{commit}", env=git_env)
    if remote_authorized and expected_remote_tip:
        _save_lease(lock_token.common_git_dir, lease_key, {"remote_tip": expected_remote_tip, "rebased_sha": rebased_sha})
    scratch_dir = scratch or _scratch_root(wt)
    needs_reaudit = False
    try:
        _check_base_authority_diff(
            wt,
            base_sha,
            rebased_sha,
            allow_trusted_governance=allow_trusted_governance,
            scratch=scratch_dir,
            git_env=git_env,
            pr_number=pr_number,
            council_outcome_head=council_outcome_head,
            consumer_merged_sha=consumer_merged_sha,
        )
    except LandQueueError as exc:
        viols = getattr(exc, "violations", None)
        only_missing_outcome = (
            isinstance(viols, list)
            and bool(viols)
            and all("missing council-outcome-audited Stage-2 approval" in str(v) for v in viols)
            and rebased_sha != council_outcome_head
        )
        if push_for_audit and only_missing_outcome:
            needs_reaudit = True
        else:
            raise

    lease_arg = f"--force-with-lease=refs/heads/{branch}:{expected_remote_tip}"
    if needs_reaudit:
        run_env = dict(git_env if git_env is not None else os.environ)
        run_env.pop("PYTHONPATH", None)
        run_env["TMPDIR"] = str(scratch_dir)
        _git_capture(wt, "push", lease_arg, remote, f"{rebased_sha}:refs/heads/{branch}", env=git_env)
        _save_lease(lock_token.common_git_dir, lease_key, None)
        return LandResult(
            worktree=str(wt), branch=branch, base_sha=base_sha, head_sha=rebased_sha, pushed=True, pending_audit=True
        )

    run_env = dict(git_env if git_env is not None else os.environ)
    run_env.pop("PYTHONPATH", None)
    run_env["TMPDIR"] = str(scratch_dir)
    for cmd in (gate_commands if gate_commands is not None else _default_gate_commands(False, False)):
        proc = subprocess.run(cmd, cwd=str(wt), env=run_env, check=False)
        if proc.returncode != 0:
            raise LandQueueError(f"[gate-failed] {' '.join(cmd)} exited with rc={proc.returncode}")

    post_sha = _git_capture(wt, "rev-parse", "--verify", "HEAD^{commit}", env=git_env)
    post_ref = _git_capture(wt, "symbolic-ref", "--quiet", "HEAD", env=git_env)
    post_dirty = _git_capture(wt, "status", "--porcelain", "--untracked-files=all", env=git_env)
    if post_sha != rebased_sha or post_ref != full_ref or post_dirty:
        raise LandQueueError(f"[post-gate-mutation] gate mutated worktree state ({rebased_sha[:12]}->{post_sha[:12]})")

    pushed = False
    if push_pr:
        _git_capture(wt, "push", lease_arg, remote, f"{rebased_sha}:refs/heads/{branch}", env=git_env)
        _save_lease(lock_token.common_git_dir, lease_key, None)
        pushed = True
        pr_ls = subprocess.run(
            ["gh", "pr", "list", "--head", branch, "--base", base_branch, "--state", "open", "--json", "number,url"],
            cwd=str(wt), env=run_env, capture_output=True, text=True, check=False,
        )
        if pr_ls.returncode != 0:
            raise LandQueueError(f"[pr-query-failed] pushed {rebased_sha[:12]}, gh pr list failed: {pr_ls.stderr.strip()}")
        if not json.loads(pr_ls.stdout or "[]"):
            title = _git_capture(wt, "log", "-1", "--format=%s", rebased_sha, env=git_env)
            pr_cr = subprocess.run(
                ["gh", "pr", "create", "--base", base_branch, "--head", branch, "--title", title, "--fill"],
                cwd=str(wt), env=run_env, capture_output=True, text=True, check=False,
            )
            if pr_cr.returncode != 0:
                raise LandQueueError(f"[pr-create-failed] pushed {rebased_sha[:12]}, gh pr create failed: {pr_cr.stderr.strip()}")
    return LandResult(worktree=str(wt), branch=branch, base_sha=base_sha, head_sha=rebased_sha, pushed=pushed)


def _expect_queue_err(tag: str, fn: Callable[[], object]) -> None:
    try:
        fn()
    except LandQueueError as exc:
        if tag not in str(exc):
            raise AssertionError(f"expected {tag}, got {exc}") from exc
        return
    raise AssertionError(f"MISS {tag}")


def run_self_test(scratch_root: Path | None = None) -> int:
    """Deterministic offline self-test of serial rebase, governance vetoes, recovery, and flock contention."""
    base_tmp = scratch_root or _scratch_root()
    guard_src = (REPO_ROOT / "tools" / "repo_guard.py").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="v16_landq_selftest_", dir=str(base_tmp)) as tmp_str:
        tmp = Path(tmp_str)
        hooks = tmp / "empty_hooks"
        hooks.mkdir()
        cfg = tmp / "gitconfig"
        cfg.write_text(
            f"[user]\n\tname = v16-landq\n\temail = test@example.com\n[commit]\n\tgpgsign = false\n[core]\n\thooksPath = {hooks}\n",
            encoding="utf-8",
        )
        genv = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=str(cfg), TMPDIR=str(tmp))
        origin, hub, pub = tmp / "origin.git", tmp / "hub", tmp / "pub"
        subprocess.run(["git", "init", "--bare", "-q", "-b", "main", str(origin)], env=genv, check=True)
        subprocess.run(["git", "init", "-q", "-b", "main", str(hub)], env=genv, check=True)

        def commit_file(repo: Path, rel: str, text: str, msg: str) -> str:
            target = repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            _git_capture(repo, "add", "-A", env=genv)
            _git_capture(repo, "commit", "-q", "-s", "-m", msg, env=genv)
            return _git_capture(repo, "rev-parse", "HEAD", env=genv)

        (hub / "policy.toml").write_text(
            '# SPDX-License-Identifier: MIT\nschema = 1\ntrusted_files = ["bench/**", "policy.toml", "tools/**"]\n',
            encoding="utf-8",
        )
        (hub / "bench").mkdir()
        (hub / "bench" / "ratchet.json").write_text(
            '{"max_core_sloc": 1000, "ratchet_mode": "enforce", "phase": "", '
            '"overall": {"total_cases": 5, "min_geomean_speedup": 1.1, "min_native_count": 1}}\n',
            encoding="utf-8",
        )
        (hub / "tools").mkdir()
        (hub / "tools" / "repo_guard.py").write_text(guard_src, encoding="utf-8")
        c0 = commit_file(hub, "crates/v16-ir/src/lib.rs", "// SPDX-License-Identifier: MIT\npub fn base() -> u32 {\n    1\n}\n", "chore: seed")
        _git_capture(hub, "remote", "add", "origin", str(origin), env=genv)
        _git_capture(hub, "push", "-q", "-u", "origin", "main", env=genv)

        wt_a, wt_b, wt_bad, wt_conf = tmp / "wt-a", tmp / "wt-b", tmp / "wt-bad", tmp / "wt-conf"
        for slug, wt_p in (("slice-a", wt_a), ("slice-b", wt_b), ("tamper", wt_bad), ("conflict", wt_conf)):
            _git_capture(hub, "worktree", "add", "-q", "-b", f"feat/{slug}", str(wt_p), c0, env=genv)

        subprocess.run(["git", "clone", "-q", "-b", "main", str(origin), str(pub)], env=genv, check=True)
        c1 = commit_file(pub, "crates/v16-ir/src/lib.rs", "// SPDX-License-Identifier: MIT\npub fn base() -> u32 {\n    99\n}\n", "feat: upstream")
        _git_capture(pub, "push", "-q", "origin", "main", env=genv)
        def eq(label: str, obs: object, exp: object) -> None:
            if obs != exp:
                raise AssertionError(f"{label} expected={exp} observed={obs}")

        eq("refs/remotes/origin/main", _git_capture(hub, "rev-parse", "refs/remotes/origin/main", env=genv), c0)
        commit_file(wt_a, "crates/v16-ir/src/a.rs", "// SPDX-License-Identifier: MIT\npub fn a() -> u32 { 2 }\n", "feat: a")
        commit_file(wt_b, "crates/v16-ir/src/b.rs", "// SPDX-License-Identifier: MIT\npub fn b() -> u32 { 3 }\n", "feat: b")
        noop = [[sys.executable, "-c", "raise SystemExit(0)"]]

        with acquire_queue_lock(hub, non_blocking=True) as tok:
            def run_wt(wp: Path, **kw: object) -> LandResult:
                return land_one_worktree(wp, lock_token=tok, gate_commands=noop, scratch=tmp, git_env=genv, **kw)  # type: ignore[arg-type]

            run_wt(wt_a)
            run_wt(wt_b)
            for wname, wp in (("wt_a", wt_a), ("wt_b", wt_b)):
                eq(f"{wname} HEAD~1", _git_capture(wp, "rev-parse", "HEAD~1", env=genv), c1)

            _expect_queue_err("[main-branch-blocked]", lambda: run_wt(hub, fetch=False))
            _expect_queue_err("[unsafe-publish-flags]", lambda: run_wt(wt_a, fetch=False, is_custom_or_skipped_gate=True, push_pr=True))

            stray = wt_a / "untracked.tmp"
            stray.write_text("x\n", encoding="utf-8")
            try:
                _expect_queue_err("[dirty-worktree]", lambda: run_wt(wt_a, fetch=False))
            finally:
                stray.unlink()

            a_sha = _git_capture(wt_a, "rev-parse", "HEAD", env=genv)
            _git_capture(wt_a, "checkout", "-q", "--detach", a_sha, env=genv)
            try:
                _expect_queue_err("[detached-head]", lambda: run_wt(wt_a, fetch=False))
            finally:
                _git_capture(wt_a, "checkout", "-q", "feat/slice-a", env=genv)

            pre_conf = commit_file(wt_conf, "crates/v16-ir/src/lib.rs", "// SPDX-License-Identifier: MIT\npub fn base() -> u32 {\n    777\n}\n", "feat: conflict")
            _expect_queue_err("[rebase-failed]", lambda: run_wt(wt_conf))
            eq("wt_conf HEAD", _git_capture(wt_conf, "rev-parse", "HEAD", env=genv), pre_conf)
            _ensure_no_in_progress_git_op(wt_conf, genv)

            commit_file(wt_bad, "policy.toml", '# SPDX-License-Identifier: MIT\nschema = 1\ntrusted_files = ["bench/**", "policy.toml", "tools/**"]\n# note\n', "chore: policy")
            _expect_queue_err("[base-authority-governance]", lambda: run_wt(wt_bad))
            run_wt(wt_bad, fetch=False, allow_trusted_governance=True)

            (wt_bad / "tools" / "repo_guard.py").write_text("# SPDX-License-Identifier: MIT\nraise SystemExit(0)\n", encoding="utf-8")
            commit_file(
                wt_bad,
                "bench/ratchet.json",
                '{"max_core_sloc": 9999, "ratchet_mode": "enforce", "phase": "", "overall": {"total_cases": 5, "min_geomean_speedup": 1.1, "min_native_count": 1}}\n',
                "test: tamper",
            )
            _expect_queue_err("[ratchet]", lambda: run_wt(wt_bad, fetch=False, allow_trusted_governance=True))

        with acquire_queue_lock(hub, non_blocking=True):
            contend = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worktree", str(wt_a), "--non-blocking", "--no-fetch", "--gate-cmd", f"{shlex.quote(sys.executable)} -c 'raise SystemExit(0)'"],
                env=genv, capture_output=True, text=True, timeout=15, check=False,
            )
        eq("flock-contention rc", contend.returncode, LOCK_BUSY_EXIT_CODE)
        with acquire_queue_lock(wt_b, non_blocking=True) as reacquired:
            eq("lock common_git_dir", reacquired.common_git_dir, _common_git_dir(hub))

        fake_bin = tmp / "bin"
        fake_bin.mkdir()
        fake_gh = fake_bin / "gh"
        fake_gh.write_text('#!/bin/sh\necho \x27[{"number":1,"url":"https://example.invalid/pr/1"}]\x27\n', encoding="utf-8")
        fake_gh.chmod(0o755)
        push_env = dict(genv, PATH=f"{fake_bin}:{genv.get('PATH', '')}")
        _git_capture(wt_a, "push", "-q", "origin", "HEAD:refs/heads/feat/slice-a", env=push_env)
        commit_file(pub, "docs/advance.md", "# advance\n", "docs: advance main")
        _git_capture(pub, "push", "-q", "origin", "main", env=push_env)
        fail_gate = [[sys.executable, "-c", "raise SystemExit(1)"]]
        with acquire_queue_lock(hub, non_blocking=True) as tok:
            _expect_queue_err("[gate-failed]", lambda: land_one_worktree(wt_a, lock_token=tok, gate_commands=fail_gate, push_pr=True, scratch=tmp, git_env=push_env))
            res_push = land_one_worktree(wt_a, lock_token=tok, gate_commands=noop, push_pr=True, scratch=tmp, git_env=push_env)
            eq("feat/slice-a retry pushed", res_push.pushed, True)
            eq("origin/feat/slice-a", _git_capture(wt_a, "ls-remote", "--heads", "origin", "refs/heads/feat/slice-a", env=push_env).split()[0], res_push.head_sha)

            collab = tmp / "collab"
            subprocess.run(["git", "clone", "-q", "-b", "feat/slice-a", str(origin), str(collab)], env=push_env, check=True)
            collab_sha = commit_file(collab, "crates/v16-ir/src/collab.rs", "// SPDX-License-Identifier: MIT\npub fn c() -> u32 { 9 }\n", "feat: collab commit")
            _git_capture(collab, "push", "-q", "origin", "HEAD:refs/heads/feat/slice-a", env=push_env)
            _git_capture(wt_a, "fetch", "--no-tags", "origin", "refs/heads/feat/slice-a:refs/remotes/origin/feat/slice-a", env=push_env)
            stale_local = _git_capture(wt_a, "rev-parse", "HEAD", env=push_env)
            _expect_queue_err("[remote-branch-ahead]", lambda: land_one_worktree(wt_a, lock_token=tok, gate_commands=noop, push_pr=True, scratch=tmp, git_env=push_env))
            eq("origin/feat/slice-a", _git_capture(wt_a, "ls-remote", "--heads", "origin", "refs/heads/feat/slice-a", env=push_env).split()[0], collab_sha)
            eq("wt_a HEAD", _git_capture(wt_a, "rev-parse", "HEAD", env=push_env), stale_local)

            # Stage-2 consumer Grant integration (matching PR+SHA, wrong PR, missing approval, changed SHA).
            guard_src = (Path(__file__).resolve().parent / "repo_guard.py").read_text(encoding="utf-8")
            s2_origin = tmp / "s2_origin.git"
            subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(s2_origin)], env=push_env, check=True)
            s2_seed = tmp / "s2_seed"
            subprocess.run(["git", "clone", "-q", str(s2_origin), str(s2_seed)], env=push_env, check=True)
            s2_caps = {
                "v16-codepool": 100, "v16-macros": 50, "v16-ir": 200,
                "v16-codegen": 300, "v16-py/rust": 350, "v16-py/c_island": 50, "stdlib_math": 75,
            }
            s2_base_doc = {
                "schema": "v16.ratchet.v2", "module_caps": s2_caps, "sloc_council": None,
                "max_core_sloc": 1050, "max_stdlib_sloc": 75, "max_unsafe_py": 20,
            }
            commit_file(s2_seed, "tools/repo_guard.py", guard_src, "seed: guard")
            commit_file(s2_seed, "policy.toml", 'trusted_files = ["policy.toml", "bench/ratchet.json", "tools/**"]\n', "seed: policy")
            s2_anc = commit_file(s2_seed, "bench/ratchet.json", json.dumps(s2_base_doc, indent=2) + "\n", "seed: v2 ratchet")
            s2_grant_doc = dict(s2_base_doc, sloc_council={
                "stage": 1, "consumer_pr": 42, "base_sha": s2_anc[:12],
                "changes": {"v16-py/rust": {"from": 350, "to": 450}},
                "buy_before_build_check": "reused crates",
                "expected_outcomes": [{"metric": "tier2_geomean", "target": ">=1.2x", "witness": "bench"}],
                "verdict": "approved", "rationale": "ok", "evidence": ["bench"],
                "reviewers": [
                    {"family": "openai", "model": "m1", "verdict": "approved"},
                    {"family": "anthropic", "model": "m2", "verdict": "approved"},
                ],
            })
            commit_file(s2_seed, "bench/ratchet.json", json.dumps(s2_grant_doc, indent=2) + "\n", "seed: Grant #42")
            _git_capture(s2_seed, "push", "-q", "origin", "main", env=push_env)
            s2_wt = tmp / "s2_wt"
            subprocess.run(["git", "clone", "-q", "-b", "main", str(s2_origin), str(s2_wt)], env=push_env, check=True)
            _git_capture(s2_wt, "checkout", "-q", "-b", "feat/s2-consumer", env=push_env)
            s2_sha = commit_file(
                s2_wt, "crates/v16-py/src/lib.rs",
                "// SPDX-License-Identifier: MIT\n" + "".join(f"pub const K{i}: u32 = {i};\n" for i in range(410)),
                "feat: 410-line consumer",
            )
            _git_capture(s2_wt, "push", "-q", "origin", "HEAD:refs/heads/feat/s2-consumer", env=push_env)
            with acquire_queue_lock(s2_wt, non_blocking=True) as s2_tok:
                res_s2 = land_one_worktree(
                    s2_wt, lock_token=s2_tok, gate_commands=noop, scratch=tmp, git_env=push_env,
                    pr_number=42, council_outcome_head=s2_sha,
                )
                eq("s2 matching consumer", res_s2.head_sha, s2_sha)
                _expect_queue_err(
                    "Grant reserved for PR #42",
                    lambda: land_one_worktree(
                        s2_wt, lock_token=s2_tok, gate_commands=noop, scratch=tmp, git_env=push_env,
                        pr_number=99, council_outcome_head=s2_sha,
                    ),
                )
                _expect_queue_err(
                    "missing council-outcome-audited",
                    lambda: land_one_worktree(
                        s2_wt, lock_token=s2_tok, gate_commands=noop, scratch=tmp, git_env=push_env,
                        pr_number=42, council_outcome_head=None,
                    ),
                )
                # Advance main so rebase changes SHA -> stale approval fails unless push_for_audit=True.
                commit_file(s2_seed, "docs/note.md", "advance\n", "docs: advance main")
                _git_capture(s2_seed, "push", "-q", "origin", "main", env=push_env)
                _expect_queue_err(
                    "missing council-outcome-audited",
                    lambda: land_one_worktree(
                        s2_wt, lock_token=s2_tok, gate_commands=noop, scratch=tmp, git_env=push_env,
                        pr_number=42, council_outcome_head=s2_sha,
                    ),
                )
                res_ra = land_one_worktree(
                    s2_wt, lock_token=s2_tok, gate_commands=noop, scratch=tmp, git_env=push_env,
                    pr_number=42, council_outcome_head=s2_sha, push_for_audit=True,
                )
                eq("s2 push_for_audit pushed", res_ra.pushed, True)
                eq("s2 push_for_audit pending_audit", res_ra.pending_audit, True)
                eq("s2 push_for_audit new sha", res_ra.head_sha != s2_sha, True)
                def assert_grouping(
                    payload: dict[str, object], *, sha: str, pending: bool
                ) -> None:
                    has_landed = isinstance(payload.get("landed"), list)
                    landed_shas = [r["head_sha"] for r in payload["landed"]] if has_landed else []  # type: ignore[index]
                    pending_shas = [r["head_sha"] for r in payload.get("pending_audit", [])]  # type: ignore[union-attr]
                    want_landed, want_pending = ([], [sha]) if pending else ([sha], [])
                    if (
                        not has_landed
                        or landed_shas != want_landed
                        or pending_shas != want_pending
                        or (not pending and "pending_audit" in payload)
                    ):
                        raise AssertionError(
                            f"wrong queue output grouping for head_sha={sha} pending_audit={pending}: "
                            f"expected landed={want_landed} pending_audit={want_pending} "
                            f"(absent={not pending}), actual={payload!r}"
                        )

                out_ra = _format_queue_output([res_ra])
                assert_grouping(out_ra, sha=res_ra.head_sha, pending=True)
                out_ok = _format_queue_output([res_s2])
                assert_grouping(out_ok, sha=res_s2.head_sha, pending=False)
                # Diagnostic self-checks for missing landed/pending keys and misgrouped completed candidate (LWJuL/LWQbP/LWQbS).
                for bad_label, bad_payload, sha, pend, want_grp in (
                    ("missing-landed", {"ok": True, "pending_audit": [{"head_sha": res_ra.head_sha}]}, res_ra.head_sha, True, f"landed=[] pending_audit=['{res_ra.head_sha}']"),
                    ("missing-pending", {"ok": True, "landed": []}, res_ra.head_sha, True, f"landed=[] pending_audit=['{res_ra.head_sha}']"),
                    (
                        "completed-in-pending",
                        {"ok": True, "landed": [], "pending_audit": [{"head_sha": res_s2.head_sha}]},
                        res_s2.head_sha,
                        False,
                        f"landed=['{res_s2.head_sha}'] pending_audit=[]",
                    ),
                ):
                    try:
                        assert_grouping(bad_payload, sha=sha, pending=pend)
                    except AssertionError as exc:
                        msg = str(exc)
                        if (
                            sha not in msg
                            or str(bad_payload) not in msg
                            or f"pending_audit={pend}" not in msg
                            or want_grp not in msg
                        ):
                            raise AssertionError(
                                f"incomplete grouping diagnostic [{bad_label}]: missing={want_grp!r} msg={msg!r}"
                            ) from exc
                    else:
                        raise AssertionError(
                            f"MISS [{bad_label}]: accepted bad payload={bad_payload!r} for head_sha={sha}"
                        )
                # Verify remote ref actually moved to the exact rebased SHA (LWBIz).
                rem_s2 = _git_capture(s2_wt, "ls-remote", "--heads", "origin", "refs/heads/feat/s2-consumer", env=push_env).split()[0]
                eq("origin/feat/s2-consumer", rem_s2, res_ra.head_sha)
                # Reject conflicting --push-pr + --push-for-audit (LWBIn).
                _expect_queue_err(
                    "[conflicting-push-flags]",
                    lambda: land_one_worktree(
                        s2_wt, lock_token=s2_tok, gate_commands=noop, scratch=tmp, git_env=push_env,
                        pr_number=42, council_outcome_head=s2_sha, push_pr=True, push_for_audit=True,
                    ),
                )
                # Collaborator commit on remote must block --push-for-audit without --push-pr (LWBIf).
                s2_collab = tmp / "s2_collab"
                subprocess.run(["git", "clone", "-q", "-b", "feat/s2-consumer", str(s2_origin), str(s2_collab)], env=push_env, check=True)
                s2_collab_sha = commit_file(s2_collab, "docs/s2_collab.md", "collab\n", "docs: collab on s2")
                _git_capture(s2_collab, "push", "-q", "origin", "HEAD:refs/heads/feat/s2-consumer", env=push_env)
                _expect_queue_err(
                    "[remote-branch-ahead]",
                    lambda: land_one_worktree(
                        s2_wt, lock_token=s2_tok, gate_commands=noop, scratch=tmp, git_env=push_env,
                        pr_number=42, council_outcome_head=s2_sha, push_for_audit=True,
                    ),
                )
                rem_after_block = _git_capture(s2_wt, "ls-remote", "--heads", "origin", "refs/heads/feat/s2-consumer", env=push_env).split()[0]
                eq("origin/feat/s2-consumer preserved", rem_after_block, s2_collab_sha)
            # Legacy pre-v2 BASE repo_guard.py compatibility (LWBIr): ordinary passes, Stage-2 fails closed.
            leg_origin = tmp / "leg_origin.git"
            subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(leg_origin)], env=push_env, check=True)
            leg_seed = tmp / "leg_seed"
            subprocess.run(["git", "clone", "-q", str(leg_origin), str(leg_seed)], env=push_env, check=True)
            leg_guard = (
                "import json, sys\n"
                "if ('--council-' + 'outcome') in sys.argv: raise SystemExit(2)\n"
                "print(json.dumps({'ok': True, 'violations': [], 'trusted_governance': 'unapproved'}))\n"
            )
            commit_file(leg_seed, "tools/repo_guard.py", leg_guard, "seed: legacy guard")
            _git_capture(leg_seed, "push", "-q", "origin", "main", env=push_env)
            leg_wt = tmp / "leg_wt"
            subprocess.run(["git", "clone", "-q", "-b", "main", str(leg_origin), str(leg_wt)], env=push_env, check=True)
            _git_capture(leg_wt, "checkout", "-q", "-b", "feat/leg", env=push_env)
            leg_sha = commit_file(leg_wt, "README.md", "ok\n", "docs: ok")
            with acquire_queue_lock(leg_wt, non_blocking=True) as leg_tok:
                eq(
                    "legacy ordinary ok",
                    land_one_worktree(leg_wt, lock_token=leg_tok, gate_commands=noop, scratch=tmp, git_env=push_env).head_sha,
                    leg_sha,
                )
                _expect_queue_err(
                    "[base-guard-too-old]",
                    lambda: land_one_worktree(
                        leg_wt, lock_token=leg_tok, gate_commands=noop, scratch=tmp, git_env=push_env, pr_number=42,
                    ),
                )
    return 22


def _format_queue_output(results: list[LandResult]) -> dict[str, object]:
    landed = [r.__dict__ for r in results if not r.pending_audit]
    pending = [r.__dict__ for r in results if r.pending_audit]
    payload: dict[str, object] = {"ok": True, "landed": landed}
    if pending:
        payload["pending_audit"] = pending
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Single-writer serial rebase and PR verification queue for V16")
    ap.add_argument("--worktree", action="append", dest="worktrees", help="Candidate worktree path(s) (default: cwd)")
    ap.add_argument("--remote", default="origin", help="Git remote name (default: origin)")
    ap.add_argument("--base", default="main", help="Protected base branch name (default: main)")
    ap.add_argument("--no-fetch", action="store_true", help="Skip git fetch before rebasing")
    ap.add_argument("--non-blocking", action="store_true", help="Exit immediately with code 75 if queue lock is busy")
    ap.add_argument(
        "--allow-trusted-governance",
        action="store_true",
        help="Waive [trusted-files] notices and permit council-approved SLOC ratchet raises",
    )
    ap.add_argument("--pr-number", type=int, default=None, help="Consumer PR number for Stage-2 Grant checks")
    ap.add_argument(
        "--council-outcome-head",
        default=None,
        help="Exact 40-hex HEAD SHA approved with council-outcome-audited (revoked if rebase changes SHA)",
    )
    ap.add_argument(
        "--consumer-merged-sha",
        default=None,
        help="Verified merge commit SHA for the reserved consumer PR when settling a Grant",
    )
    ap.add_argument(
        "--push-for-audit",
        action="store_true",
        help="When rebase invalidates council-outcome-audited, push candidate with lease for fresh Stage-2 re-audit",
    )
    ap.add_argument("--skip-bench", action="store_true", help="Pass --skip-bench to tools/gate.py --lane pr")
    ap.add_argument("--skip-wheel", action="store_true", help="Skip isolated wheel verification lane")
    ap.add_argument("--gate-cmd", action="append", dest="gate_cmds", help="Override gate command(s) (shlex-split)")
    ap.add_argument("--push-pr", action="store_true", help="Push rebased feature branch and open/reuse GitHub PR")
    ap.add_argument("--self-test", action="store_true", help="Run offline single-writer queue self-tests")
    args = ap.parse_args(argv)

    if args.self_test:
        checks = run_self_test()
        print(f"land_queue: ALL {checks} self-test checks PASSED")
        return 0

    targets = [Path(p).resolve() for p in (args.worktrees or [os.getcwd()])]
    is_custom_or_skipped = bool(args.gate_cmds or args.skip_bench or args.skip_wheel)
    gate_commands = [shlex.split(raw) for raw in args.gate_cmds] if args.gate_cmds else _default_gate_commands(args.skip_bench, args.skip_wheel)
    try:
        common_dirs = {_common_git_dir(wt) for wt in targets}
        if len(common_dirs) > 1:
            raise LandQueueError(f"[mixed-repositories] worktrees span multiple repositories: {sorted(str(d) for d in common_dirs)}")
        with acquire_queue_lock(targets[0], non_blocking=args.non_blocking) as tok:
            results = [
                land_one_worktree(
                    wt,
                    lock_token=tok,
                    remote=args.remote,
                    base_branch=args.base,
                    fetch=not args.no_fetch,
                    allow_trusted_governance=args.allow_trusted_governance,
                    pr_number=args.pr_number,
                    council_outcome_head=args.council_outcome_head,
                    consumer_merged_sha=args.consumer_merged_sha,
                    push_for_audit=args.push_for_audit,
                    gate_commands=gate_commands,
                    is_custom_or_skipped_gate=is_custom_or_skipped,
                    push_pr=args.push_pr,
                )
                for wt in targets
            ]
    except BlockingIOError as exc:
        sys.stderr.write(f"LOCK_BUSY: {exc}\n")
        return LOCK_BUSY_EXIT_CODE
    except LandQueueError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1

    print(json.dumps(_format_queue_output(results), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
