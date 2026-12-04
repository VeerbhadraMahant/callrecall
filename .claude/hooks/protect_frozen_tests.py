"""PreToolUse hook: block edits to the frozen Phase 0 tests."""

import json
import os
import re
import sys
from pathlib import Path

MSG = (
    "tests/contract and tests/test_frozen_contract.py are frozen by the project owner; "
    "add new tests elsewhere"
)
ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]).resolve()
WRITE_OPS = re.compile(r"\b(rm|mv|cp|tee|git\s+(checkout|restore|rm))\b|sed\s+-\w*i|>")


def frozen(path: str) -> bool:
    p = Path(path)
    p = (p if p.is_absolute() else ROOT / p).resolve()
    contract = (ROOT / "tests" / "contract").resolve()
    return p == contract or contract in p.parents or p == (ROOT / "tests" / "test_frozen_contract.py")


def main() -> int:
    data = json.load(sys.stdin)
    tool_input = data.get("tool_input") or {}
    if data.get("tool_name") == "Bash":
        cmd = tool_input.get("command", "").replace("\\", "/")
        hit = "tests/contract" in cmd or "test_frozen_contract" in cmd
        blocked = hit and WRITE_OPS.search(cmd)
    else:
        path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
        blocked = path and frozen(path)
    if blocked:
        print(MSG, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
