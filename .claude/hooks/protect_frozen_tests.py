"""PreToolUse hook: protect the frozen contract tests once git tag contract-v1 exists.

Active only when the tag exists or CALLRECALL_FREEZE_FORCE=1 (there is no way to force it off).
"""

import itertools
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
    "del", "erase", "rmdir", "ri", "copy", "move", "ren", "sc", "ni",
}
GIT_WRITES = {"checkout", "restore", "rm", "mv", "reset", "stash", "apply", "merge", "rebase", "pull"}
WRAPPERS = {"uv", "uvx", "run", "sudo", "env", "exec", "command", "xargs", "time", "nohup"}
MSG_FLAGS = {"-m", "--message", "-F", "--file", "-am"}
SEPARATORS = {";", "&&", "||", "|", "&"}
TAG_FLAGS = {"-f", "--force", "-d", "--delete"}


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
    segments = [[]]
    for tok in tokens:
        if tok in SEPARATORS:
            segments.append([])
        else:
            segments[-1].append(tok)
    return [_drop_git_messages(seg) for seg in segments]


def _name(tok: str) -> str:
    return tok.lower().rsplit("/", 1)[-1].removesuffix(".exe")


def _command(seg: list[str]) -> tuple[str, list[str]]:
    """The segment's real command and its args, skipping wrappers, env assignments and flags."""
    for i, tok in enumerate(seg):
        if _name(tok) in WRAPPERS or tok.startswith("-") or re.fullmatch(r"\w+=.*", tok):
            continue
        return _name(tok), seg[i + 1 :]
    return "", []


def _git_sub(args: list[str]) -> tuple[str, list[str]]:
    i = 0
    while i < len(args):
        if args[i] in ("-C", "-c"):
            i += 2
        elif args[i].startswith("-"):
            i += 1
        else:
            return args[i].lower(), args[i + 1 :]
    return "", []


def _drop_git_messages(seg: list[str]) -> list[str]:
    # Commit and tag messages are prose, not paths: ignore them, but only for git.
    if _command(seg)[0] != "git":
        return seg
    out, skip = [], False
    for tok in seg:
        if skip:
            skip = False
        elif tok in MSG_FLAGS or tok.startswith("--message="):
            skip = tok in MSG_FLAGS
        else:
            out.append(tok)
    return out


def _has_fragment(tok: str) -> bool:
    return any(f in tok.lower() for f in FRAGMENTS)


def _write_op(seg: list[str]) -> bool:
    name, args = _command(seg)
    if name in WRITE_CMDS:
        return True
    if name in ("sed", "perl"):
        return any(re.match(r"-[a-z]*i", t) or t.startswith("--in-place") for t in args)
    if name == "git":
        return _git_sub(args)[0] in GIT_WRITES
    return name.startswith("python") and "-c" in args[:1]


def _repair_form(seg: list[str]) -> bool:
    name, args = _command(seg)
    if name != "git":
        return False
    sub, rest = _git_sub(args)
    if sub == "checkout":
        return "contract-v1" in rest and "--" in rest
    if sub == "restore":
        return "--source=contract-v1" in rest or any(
            a == "--source" and b == "contract-v1" for a, b in itertools.pairwise(rest)
        )
    return False


def _tag_tamper(seg: list[str]) -> bool:
    if not any("contract-v1" in t for t in seg):
        return False
    name, args = _command(seg)
    if name != "git":
        return _write_op(seg)  # e.g. rm .git/refs/tags/contract-v1
    sub, rest = _git_sub(args)
    flags = [t for t in rest if t.startswith("-")]
    short_fd = any(re.fullmatch(r"-[A-Za-z]*[fd][A-Za-z]*", t) for t in flags)
    if sub == "update-ref":
        return True
    if sub == "tag":
        return short_fd or any(t in TAG_FLAGS for t in flags)
    if sub in ("push", "fetch"):
        return short_fd or any(t in TAG_FLAGS or t == "--mirror" for t in flags) or any(
            t.startswith((":", "+")) for t in rest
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
    for seg in _segments(cmd):
        if _tag_tamper(seg):
            return TAG_MSG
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
