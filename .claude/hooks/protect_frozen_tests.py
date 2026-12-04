"""PreToolUse hook: protect the frozen contract tests once git tag contract-v1 exists.

Active only when the tag exists or CALLRECALL_FREEZE_FORCE=1 (there is no way to force it off).
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

MSG = (
    "tests/contract, tests/test_frozen_contract.py and the protect_frozen_tests.py hook are "
    "frozen by the project owner; add new tests elsewhere"
)
TAG_MSG = "the git tag contract-v1 must not be deleted or moved"
ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]).resolve()
FRAGMENTS = ("tests/contract", "test_frozen_contract", "protect_frozen_tests")
FROZEN_FILES = (
    ROOT / "tests" / "test_frozen_contract.py",
    ROOT / ".claude" / "hooks" / "protect_frozen_tests.py",
)
WRITE_OPS = re.compile(
    r"\b(rm|mv|cp|tee|truncate|dd|install|remove-item|set-content|add-content|out-file"
    r"|move-item|copy-item|rename-item|new-item)\b"
    r"|\bsed\s+(-\S+\s+)*-\w*i|\bperl\s+(-\S+\s+)*-\w*i"
    r"|\bgit\s+(checkout|restore|rm|mv|reset|stash)\b|\bpython3?(\.exe)?\s+-c\b"
)
# Redirect targets only; fd redirects such as 2>&1 start with '&' and are skipped.
REDIRECT = re.compile(r"\d*>>?\s*([^\s&|;<>][^\s|;<>]*)")
TAG_OPS = re.compile(
    r"\btag\s+(-\w*[df]\w*|--delete|--force)\b|--delete\b|push\b.*:refs/tags|update-ref\s+-d\b"
)


def tag_exists() -> bool:
    try:
        r = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "-q", "--verify", "refs/tags/contract-v1"],
            capture_output=True,
            check=False,
        )
    except OSError:
        return False
    return r.returncode == 0


def frozen_path(path: str) -> bool:
    p = Path(path)
    p = (p if p.is_absolute() else ROOT / p).resolve()
    contract = (ROOT / "tests" / "contract").resolve()
    return p == contract or contract in p.parents or p in [f.resolve() for f in FROZEN_FILES]


def frozen_command(cmd: str) -> str | None:
    text = cmd.replace("\\", "/")
    low = text.lower()
    if "contract-v1" in low and TAG_OPS.search(low):
        return TAG_MSG
    if not any(f in low for f in FRAGMENTS):
        return None
    if WRITE_OPS.search(low):
        return MSG
    if any(any(f in t.lower() for f in FRAGMENTS) for t in REDIRECT.findall(text)):
        return MSG
    return None


def main() -> int:
    try:
        data = json.load(sys.stdin)
        tool_input = data.get("tool_input") or {}
        tool = data.get("tool_name", "")
    except (ValueError, AttributeError):
        print("protect_frozen_tests: unparseable hook input", file=sys.stderr)
        return 2
    if os.environ.get("CALLRECALL_FREEZE_FORCE") != "1" and not tag_exists():
        return 0
    reason = None
    if tool in ("Bash", "PowerShell"):
        reason = frozen_command(str(tool_input.get("command", "")))
    else:
        path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
        if path and frozen_path(path):
            reason = MSG
    if reason:
        print(reason, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
