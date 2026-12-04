import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "contract-v1"
FROZEN = ["tests/contract", "tests/test_frozen_contract.py", ".claude/hooks/protect_frozen_tests.py"]


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False)


def test_contract_unchanged_since_tag():
    assert _git("rev-parse", "-q", "--verify", f"refs/tags/{TAG}").returncode == 0, (
        f"tag {TAG} missing"
    )
    diff = _git("diff", "--exit-code", "--ignore-cr-at-eol", TAG, "--", *FROZEN)
    assert diff.returncode == 0, f"frozen files changed since {TAG}:\n{diff.stdout}"
    status = _git("status", "--porcelain", "--untracked-files=all", "--", "tests/contract")
    assert status.stdout.strip() == "", f"untracked or modified files:\n{status.stdout}"


def test_hook_still_configured():
    settings = (ROOT / ".claude" / "settings.json").read_text(encoding="utf-8")
    assert "protect_frozen_tests.py" in settings
