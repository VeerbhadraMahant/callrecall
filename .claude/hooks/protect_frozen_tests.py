"""PreToolUse hook: protect the frozen contract tests once git tag contract-v1 exists.

Active only when the tag exists or CALLRECALL_FREEZE_FORCE=1 (there is no way to force it off).
"""

import json
import os
import re
import shlex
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
WRITE_CMDS = {
    "rm", "mv", "cp", "tee", "truncate", "dd", "install", "remove-item", "set-content",
    "add-content", "out-file", "move-item", "copy-item", "rename-item", "new-item",
}
GIT_WRITES = {"checkout", "restore", "rm", "mv", "reset", "stash", "apply", "merge", "rebase", "pull"}
MSG_FLAGS = {"-m", "--message", "-F", "--file", "-am"}
SEPARATORS = {";", "&&", "||", "|", "&"}
TAG_FLAGS = {"-f", "--force", "-d", "--delete", "update-ref"}


def tag_exists() -> bool:
    try:
        r = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "-q", "--verify", "refs/tags/contract-v1^{commit}"],
            capture_output=True,
            check=False,
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return False
    return r.returncode == 0


def frozen_path(path: str) -> bool:
    p = Path(path)
    p = (p if p.is_absolute() else ROOT / p).resolve()
    contract = (ROOT / "tests" / "contract").resolve()
    return p == contract or contract in p.parents or p in [f.resolve() for f in FROZEN_FILES]


def _segments(cmd: str) -> list[list[str]]:
    text = cmd.replace("\\", "/").replace("\n", " ; ")
    try:
        lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        tokens = text.split()
    segments, skip = [[]], False
    for tok in tokens:
        if skip:
            skip = False
            continue
        if tok in MSG_FLAGS or tok.startswith("--message="):
            skip = tok in MSG_FLAGS
            continue
        if tok in SEPARATORS:
            segments.append([])
            continue
        segments[-1].append(tok)
    return segments


def _has_fragment(tok: str) -> bool:
    return any(f in tok.lower() for f in FRAGMENTS)


def _write_op(seg: list[str]) -> bool:
    names = [t.lower().rsplit("/", 1)[-1].removesuffix(".exe") for t in seg]
    if any(n in WRITE_CMDS for n in names):
        return True
    if any(n in ("sed", "perl") for n in names) and any(re.match(r"-[a-z]*i", t) for t in seg):
        return True
    if "git" in names and any(n in GIT_WRITES for n in names):
        return True
    return any(n.startswith("python") for n in names) and "-c" in seg


def _repair_form(seg: list[str]) -> bool:
    if "git" not in seg:
        return False
    if "checkout" in seg:
        return "contract-v1" in seg and "--" in seg
    if "restore" in seg:
        return "--source=contract-v1" in seg or (
            "--source" in seg and seg[seg.index("--source") + 1 : seg.index("--source") + 2]
            == ["contract-v1"]
        )
    return False


def _redirect_hits_frozen(seg: list[str]) -> bool:
    for i, tok in enumerate(seg):
        if tok.startswith(">") and not tok.startswith(">&"):
            target = tok.lstrip(">") or (seg[i + 1] if i + 1 < len(seg) else "")
            if _has_fragment(target):
                return True
    return False


def frozen_command(cmd: str) -> str | None:
    segments = _segments(cmd)
    flat = [t for seg in segments for t in seg]
    if any("contract-v1" in t for t in flat):
        for t in flat:
            if t in TAG_FLAGS or t.startswith(":") or re.fullmatch(r"-[A-Za-z]*[fd][A-Za-z]*", t):
                return TAG_MSG
    for seg in segments:
        if _redirect_hits_frozen(seg):
            return MSG
        if any(_has_fragment(t) for t in seg) and _write_op(seg) and not _repair_form(seg):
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
