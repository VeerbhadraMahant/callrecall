import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / ".claude" / "hooks" / "protect_frozen_tests.py"


def _run(payload, force=True, project=ROOT):
    env = {k: v for k, v in os.environ.items() if k != "CALLRECALL_FREEZE_FORCE"}
    env["CLAUDE_PROJECT_DIR"] = str(project)
    if force:
        env["CALLRECALL_FREEZE_FORCE"] = "1"
    data = payload if isinstance(payload, str) else json.dumps(payload)
    return subprocess.run(
        [sys.executable, str(HOOK)], input=data, env=env, capture_output=True, text=True,
        check=False,
    ).returncode


def _edit(path):
    return {"tool_name": "Edit", "tool_input": {"file_path": path}}


def _cmd(cmd, tool="Bash"):
    return {"tool_name": tool, "tool_input": {"command": cmd}}


def test_edit_in_contract_blocked_both_slash_styles():
    assert _run(_edit(str(ROOT / "tests" / "contract" / "x.py"))) == 2
    assert _run(_edit(str(ROOT).replace("\\", "/") + "/tests/contract/x.py")) == 2
    win = str(ROOT).replace("/", "\\") + "\\tests\\contract\\x.py"
    assert _run(_edit(win)) == 2


def test_edit_in_src_allowed():
    assert _run(_edit(str(ROOT / "src" / "callrecall" / "db.py"))) == 0


def test_bash_rm_blocked():
    assert _run(_cmd("rm tests/contract/x.py")) == 2


def test_powershell_remove_item_blocked():
    assert _run(_cmd(r"Remove-Item tests\contract\x.py", "PowerShell")) == 2


def test_readonly_command_allowed():
    assert _run(_cmd("uv run pytest tests/contract 2>&1 | tail")) == 0


def test_redirect_into_frozen_blocked():
    assert _run(_cmd("echo hi > tests/contract/x.py")) == 2


def test_tag_delete_blocked():
    assert _run(_cmd("git tag -d contract-v1")) == 2


def test_garbage_stdin_blocked():
    assert _run("not json") == 2


def test_inactive_without_force_or_tag(tmp_path):
    path = str(tmp_path / "tests" / "contract" / "x.py")
    assert _run(_edit(path), force=False, project=tmp_path) == 0


def test_false_positives_allowed():
    assert _run(_cmd('git commit -m "touch tests/contract docs, install deps"')) == 0
    assert _run(_cmd(r'grep -rn "cp\|rm" tests/contract')) == 0
    assert _run(_cmd("git checkout contract-v1 -- tests/contract")) == 0
    assert _run(_cmd("git restore --source contract-v1 tests/contract")) == 0


def test_chained_repair_with_write_blocked():
    assert _run(_cmd("git checkout contract-v1 -- tests/contract && rm tests/contract/x.py")) == 2


def test_tag_tampering_blocked():
    assert _run(_cmd("git tag -a -f contract-v1")) == 2
    assert _run(_cmd("git update-ref refs/tags/contract-v1 HEAD")) == 2
    assert _run(_cmd("git push origin :contract-v1")) == 2
    assert _run(_cmd("git push --delete origin contract-v1")) == 2
    assert _run(_cmd("git -C . tag -fa contract-v1 HEAD")) == 2


def test_arguments_are_not_commands():
    # Only the command itself (after wrappers like `uv run`) decides whether it writes.
    assert _run(_cmd("grep -rn rm tests/contract")) == 0
    assert _run(_cmd("grep -rn install tests/contract")) == 0
    assert _run(_cmd("uv run pytest tests/contract -k install")) == 0
    assert _run(_cmd("uv run python -m pytest tests/contract -c x.ini")) == 0
    assert _run(_cmd("git diff contract-v1 HEAD -d -- tests/contract")) == 0
    assert _run(_cmd("git log --oneline contract-v1 -- tests/contract")) == 0
    assert _run(_cmd("git tag -l contract-v1")) == 0


def test_wrapped_and_long_option_writes_blocked():
    assert _run(_cmd("sed --in-place s/a/b/ tests/contract/x.py")) == 2
    assert _run(_cmd("rm -m tests/contract/x.py")) == 2
    assert _run(_cmd("xargs rm tests/contract/x.py")) == 2
    assert _run(_cmd("sudo rm tests/contract/x.py")) == 2
    assert _run(_cmd('uv run python -c "open(\'tests/contract/x.py\', \'w\')"')) == 2
    assert _run(_cmd("git -C . rm tests/contract/x.py")) == 2
    assert _run(_cmd(r"del tests\contract\x.py", "PowerShell")) == 2


def test_tag_file_removal_blocked():
    assert _run(_cmd("rm .git/refs/tags/contract-v1")) == 2
