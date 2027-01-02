# SPDX-License-Identifier: MIT
"""Exercise both governance adapters offline against the same Git objects."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from land_queue import LandQueueError, _check_base_authority_diff

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/bench-governance-guard.yml"
LABEL = "trusted-bench-governance"
OUTCOME_LABEL = "council-outcome-audited"


def _run_workflow(
    repo: Path, base: str, head: str, scratch: Path, *, action: str, label: str, live: bool, attempt: int = 1,
    api_error: str | None = None, pr_number: int = 1, live_labels_list: list[str] | None = None,
    consumer_pull: dict[str, object] | None = None, consumer_pull_rc: int = 0,
    status_store: Path | None = None, final_pull_labels: list[str] | None = None,
) -> tuple[int, str]:
    # BaseLoader keeps the YAML key 'on' a string. Exercise the real step and its event bindings.
    workflow = yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    trigger = workflow["on"]["pull_request_target"]
    if "main" not in trigger["branches"] or action not in trigger["types"]:
        raise AssertionError(f"missing governance trigger: main/{action}")
    if action not in ("labeled", "unlabeled"):
        ci = yaml.load(WORKFLOW.with_name("ci.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        ci_trigger = ci["on"]["pull_request"]
        if "main" not in ci_trigger["branches"] or action not in ci_trigger["types"]:
            raise AssertionError(f"missing ci-ok trigger: main/{action}")
    concurrency = workflow["concurrency"]
    if concurrency["cancel-in-progress"] != "false" or concurrency["group"] != "bench-governance-guard-${{ github.event.pull_request.number }}":
        raise AssertionError("per-PR governance events must serialize so overlapping approvals keep receipts while revocations run")
    if workflow["permissions"].get("statuses") != "write":
        raise AssertionError("governance workflow requires statuses: write for SHA-bound approval receipts")
    job = workflow["jobs"]["evaluate"]
    step, = job["steps"]
    if job["name"] != "bench-governance-guard" or any(
        key in scope for scope in (job, step) for key in ("if", "continue-on-error")
    ):
        raise AssertionError("the required governance check must run unconditionally and propagate failures")
    inputs = {
        "${{ github.token }}": "offline",
        "${{ github.repository }}": "fixture/repo",
        "${{ github.event.action }}": action,
        "${{ github.event.label.name }}": label,
        "${{ github.event.pull_request.number }}": str(pr_number),
        "${{ github.event.pull_request.base.sha }}": base,
        "${{ github.event.pull_request.head.sha }}": head,
    }
    (scratch / "python3").symlink_to(sys.executable)
    st_file = status_store if status_store is not None else (scratch / "statuses.json")
    mock_gh = scratch / "mock_gh.py"
    mock_gh.write_text('''import json, os, sys
from pathlib import Path

args = sys.argv[1:]
pr = os.environ["PR_NUMBER"]
rt = Path(os.environ["RUNNER_TEMP"])
st_path = Path(os.environ["STATUS_STORE"])
endpoint = f"repos/fixture/repo/issues/{pr}/labels"

def load_st():
    return json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists() else {}

def save_st(data):
    st_path.write_text(json.dumps(data), encoding="utf-8")

if args == ["api", "--paginate", "--slurp", endpoint]:
    print(os.environ["PAGES"])
    sys.exit(int(os.environ["API_RC"]))
if args == ["api", f"repos/fixture/repo/pulls/{pr}"]:
    print(os.environ["PULL"])
    sys.exit(0)
if args == ["api", "repos/fixture/repo/pulls/42"]:
    rc = int(os.environ["CONSUMER_PULL_RC"])
    if rc == 0:
        print(os.environ["CONSUMER_PULL"])
    sys.exit(rc)
if args == ["api", "-X", "DELETE", f"{endpoint}/trusted-bench-governance"]:
    (rt / "revoked").touch()
    sys.exit(0)
if args == ["api", "-X", "DELETE", f"{endpoint}/council-outcome-audited"]:
    (rt / "revoked-outcome").touch()
    sys.exit(0)
if len(args) == 4 and args[:3] == ["api", "--paginate", "--slurp"] and args[3].startswith("repos/fixture/repo/commits/") and args[3].endswith("/statuses"):
    sha = args[3].split("/")[4]
    items = load_st().get(sha, [])
    print(json.dumps([items]))
    sys.exit(0)
if len(args) == 10 and args[:3] == ["api", "-X", "POST"] and args[3].startswith("repos/fixture/repo/statuses/"):
    sha = args[3].split("/")[4]
    fields = {}
    for i in (4, 6, 8):
        if args[i] != "-f" or "=" not in args[i + 1]:
            sys.exit(2)
        k, v = args[i + 1].split("=", 1)
        fields[k] = v
    data = load_st()
    data.setdefault(sha, []).insert(0, fields)
    save_st(data)
    sys.exit(0)
sys.exit(2)
''', encoding="utf-8")
    gh = scratch / "gh"
    gh.write_text('#!/bin/sh\nset -eu\nexec "$RUNNER_TEMP/python3" -I "$RUNNER_TEMP/mock_gh.py" "$@"\n', encoding="utf-8")
    gh.chmod(0o755)
    # Rewrite the one expected remote to the fixture and forbid network transports.
    names = live_labels_list if live_labels_list is not None else ([LABEL] if live else [])
    pages_payload = json.dumps([[{"name": "other"}], [{"name": n} for n in names]]) if names else "[[]]"
    env = {
        **{key: inputs[value] for key, value in step["env"].items()},
        "PATH": f"{scratch}:{os.environ['PATH']}", "TMPDIR": str(scratch), "RUNNER_TEMP": str(scratch),
        "GITHUB_RUN_ATTEMPT": str(attempt), "API_RC": "1" if api_error == "exit" else "0",
        "PAGES": pages_payload, "STATUS_STORE": str(st_file),
        "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_ALLOW_PROTOCOL": "file",
        "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": f"url.{repo.as_uri()}.insteadOf",
        "GIT_CONFIG_VALUE_0": "https://x-access-token:offline@github.com/fixture/repo.git",
    }
    if api_error == "malformed":
        env["PAGES"] = '[[{"name":"trusted-bench-governance"}],{}]'
    event = {"title": "Review", "body": None, "draft": False, "state": "open", "updated_at": "2027-01-01T00:00:00Z"}
    event_path = scratch / "event.json"
    event_path.write_text(json.dumps({"pull_request": event}), encoding="utf-8")
    env["GITHUB_EVENT_PATH"] = str(event_path)
    pull_names = final_pull_labels if final_pull_labels is not None else names
    pull_labels = [] if api_error == "revoked" else [{"name": n} for n in pull_names]
    current = {
        **event,
        "base": {"ref": "other" if api_error == "branch" else "main", "sha": head if api_error == "retarget" else base},
        "head": {"sha": base if api_error == "push" else head},
        "labels": pull_labels,
    }
    if api_error in event:
        current[api_error] = {"draft": True, "state": "closed", "updated_at": "2027-01-01T00:01:00Z"}.get(api_error, "edited")
    env["PULL"] = json.dumps(current)
    env["CONSUMER_PULL"] = json.dumps(
        consumer_pull if consumer_pull is not None else {"merged": False, "merge_commit_sha": None}
    )
    env["CONSUMER_PULL_RC"] = str(consumer_pull_rc)
    proc = subprocess.run(["bash", "-c", step["run"]], env=env, cwd=scratch, capture_output=True, text=True, timeout=30)
    if (scratch / "revoked").exists() != (LABEL in names and action == "synchronize"):
        raise AssertionError(f"wrong label revocation for {action}/{head}: {proc.stderr}")
    if (scratch / "revoked-outcome").exists() != (OUTCOME_LABEL in names and action == "synchronize"):
        raise AssertionError(f"wrong outcome-label revocation for {action}/{head}: {proc.stderr}")
    return proc.returncode, proc.stdout + proc.stderr


_NEGATED_COUNCIL_RE = re.compile(
    r"\b(?:do\s+not|don't|never|cannot|can't|not|no)\b[^.;\n]*"
    r"\b(?:permit|allow|waive|approv|accept|qualifying)\w*[^.;\n]*(?:council|sloc)"
    r"|\b(?:no|without|exclude[sd]?|forbid[s]?|deny|denies)\b[^.;\n]*(?:council|sloc)"
    r"|\b(?:council|sloc)\b[^.;\n]*\b(?:do\s+not|don't|never|cannot|can't|not)\b[^.;\n]*"
    r"\b(?:permit|allow|waive|approv|accept)\w*",
    re.IGNORECASE,
)


def assert_approval_help_text(label: str, text: str) -> None:
    low = text.lower()
    if "only" in low and "trusted-files" in low:
        raise AssertionError(f"{label} describes approval as path-only: {text!r}")
    if ("trusted-files" not in low and "path-only" not in low) or "council" not in low or "sloc" not in low:
        raise AssertionError(f"{label} must explain both protected-path and council SLOC approval: {text!r}")
    for clause in re.split(r"[;\n]", text):
        if _NEGATED_COUNCIL_RE.search(clause):
            raise AssertionError(f"{label} denies or negates council SLOC approval in {clause!r}: {text!r}")


def check_adapters(
    tmp: Path,
    repo: Path,
    base: str,
    head: str,
    *,
    approved: bool,
    veto: str | None,
    require_workflow_help: bool = False,
) -> None:
    subprocess.run(["git", "-C", str(repo), "update-ref", "refs/pull/1/head", head], check=True)
    try:
        _check_base_authority_diff(repo, base, head, allow_trusted_governance=approved, scratch=tmp)
    except LandQueueError as exc:
        queue = 1, str(exc)
    else:
        queue = 0, ""
    with tempfile.TemporaryDirectory(dir=tmp) as scratch:
        workflow = _run_workflow(
            repo, base, head, Path(scratch), action="labeled" if approved else "opened", label=LABEL if approved else "", live=approved,
        )
    for adapter, (rc, output) in (("queue", queue), ("workflow", workflow)):
        if (rc == 0) != (veto is None) or (veto is not None and veto not in output):
            raise AssertionError(f"{adapter} {head} {approved=} expected {veto=!r}, got {rc=} {output}")
    if require_workflow_help:
        assert_approval_help_text(f"workflow veto {head}", workflow[1])


def check_settlement_adapters(
    tmp: Path,
    repo: Path,
    base: str,
    head: str,
    *,
    consumer_pull: dict[str, object] | None,
    consumer_pull_rc: int = 0,
    consumer_view: dict[str, object] | None = None,
    consumer_view_rc: int = 0,
    consumer_merged_sha: str | None,
    require_gh_view: bool = False,
    veto: str | None,
    label_name: str,
) -> None:
    subprocess.run(["git", "-C", str(repo), "update-ref", "refs/pull/1/head", head], check=True)
    with tempfile.TemporaryDirectory(dir=tmp) as q_tmp:
        q_root = Path(q_tmp)
        q_bin = q_root / "bin"
        q_work = q_root / "work"
        q_bin.mkdir()
        q_work.mkdir()
        gh_hit = q_root / "gh_view_hit"
        gh = q_bin / "gh"
        gh.write_text(
            '''#!/bin/sh
set -eu
case "$*" in
    "pr view 42 --json state,mergedAt,mergeCommit")
        touch "$GH_VIEW_HIT"
        if [ "$CONSUMER_VIEW_RC" -eq 0 ]; then printf '%s\\n' "$CONSUMER_VIEW"; fi
        exit "$CONSUMER_VIEW_RC"
        ;;
    *) exit 2 ;;
esac
''',
            encoding="utf-8",
        )
        gh.chmod(0o755)
        q_env = {
            **os.environ,
            "PATH": f"{q_bin}:{os.environ.get('PATH', '')}",
            "CONSUMER_VIEW": json.dumps(
                consumer_view if consumer_view is not None else {"state": "OPEN", "mergedAt": None, "mergeCommit": None}
            ),
            "CONSUMER_VIEW_RC": str(consumer_view_rc),
            "GH_VIEW_HIT": str(gh_hit),
        }
        try:
            _check_base_authority_diff(
                repo, base, head, allow_trusted_governance=True, scratch=q_work,
                git_env=q_env, consumer_merged_sha=consumer_merged_sha,
            )
        except LandQueueError as exc:
            queue = 1, str(exc)
        else:
            queue = 0, ""
        if gh_hit.exists() != require_gh_view:
            raise AssertionError(
                f"queue settlement [{label_name}] gh pr view called={gh_hit.exists()} expected={require_gh_view}"
            )
    with tempfile.TemporaryDirectory(dir=tmp) as scratch:
        workflow = _run_workflow(
            repo, base, head, Path(scratch),
            action="labeled", label=LABEL, live=True, pr_number=1,
            consumer_pull=consumer_pull, consumer_pull_rc=consumer_pull_rc,
        )
    for adapter, (rc, output) in (("queue", queue), ("workflow", workflow)):
        ok = rc == 0
        want_ok = veto is None
        if ok != want_ok or (veto is not None and veto not in output):
            raise AssertionError(
                f"{adapter} settlement [{label_name}] base={base[:12]} head={head[:12]} "
                f"consumer_merged_sha={consumer_merged_sha!r} consumer_pull={consumer_pull!r} "
                f"consumer_pull_rc={consumer_pull_rc} consumer_view={consumer_view!r} "
                f"consumer_view_rc={consumer_view_rc} expected={veto!r} got_rc={rc} output={output!r}"
            )


def check_stale_approval(tmp: Path, repo: Path, base: str, head: str) -> int:
    # Even if synchronize never ran, another event cannot spend a prior head's label.
    cases = [
        ("synchronize", "", True, 1),
        ("edited", "", True, 1),  # retarget back to main without changing the head
        ("edited", "", False, 1),
        ("reopened", "", True, 1),
        ("unlabeled", LABEL, True, 1),
        ("ready_for_review", "", True, 1),
        ("unlabeled", "other", True, 1),
        ("labeled", LABEL, True, 2),
        ("labeled", "other", True, 1),
        ("labeled", LABEL, False, 1),
        ("unlabeled", LABEL, False, 1),
    ]
    for action, label, live, attempt in cases:
        with tempfile.TemporaryDirectory(dir=tmp) as scratch:
            rc, output = _run_workflow(repo, base, head, Path(scratch), action=action, label=label, live=live, attempt=attempt)
        if rc == 0 or "[trusted-files]" not in output:
            raise AssertionError(f"expected path veto for {action=} {label=} {live=} {attempt=}: {rc=} {output}")
    # A delayed labeled event for the old head cannot approve the current pull ref.
    with tempfile.TemporaryDirectory(dir=tmp) as scratch:
        rc, output = _run_workflow(repo, base, base, Path(scratch), action="labeled", label=LABEL, live=True)
    if rc == 0 or "PR head changed" not in output:
        raise AssertionError(f"expected stale event rejection for {base=} {head=}: {rc=} {output}")
    failures = {
        "exit": "CalledProcessError",
        "malformed": "Invalid GitHub label pages",
        "revoked": "revoked or superseded",
        "title": "revoked or superseded",
        "body": "revoked or superseded",
        "draft": "revoked or superseded",
        "state": "revoked or superseded",
        "branch": "base or head changed",
        "retarget": "base or head changed",
        "push": "base or head changed",
    }
    for error, reason in failures.items():
        with tempfile.TemporaryDirectory(dir=tmp) as scratch:
            rc, output = _run_workflow(repo, base, head, Path(scratch), action="labeled", label=LABEL, live=True, api_error=error)
        if rc == 0 or reason not in output:
            raise AssertionError(f"expected failed approval ({error}, {reason=}): {rc=} {output}")
    # Label additions advance updated_at on GitHub without invalidating the sibling approval.
    with tempfile.TemporaryDirectory(dir=tmp) as scratch:
        rc, output = _run_workflow(repo, base, head, Path(scratch), action="labeled", label=LABEL, live=True, api_error="updated_at")
    if rc != 0:
        raise AssertionError(f"updated_at alone should not reject fresh approval: {rc=} {output}")
    return len(cases) + len(failures) + 2
