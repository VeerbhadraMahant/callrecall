import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG_REF = "refs/tags/contract-v1^{commit}"
FROZEN = ["tests/contract", "tests/test_frozen_contract.py", ".claude/hooks/protect_frozen_tests.py"]
CONTRACT_TESTS = {
    "tests/contract/test_migrate.py::test_migrate_is_idempotent",
    "tests/contract/test_schema.py::test_extension_and_tables",
    "tests/contract/test_schema.py::test_embedding_column_is_fixed_dim_vector",
    "tests/contract/test_schema.py::test_tsv_is_stored_generated",
    "tests/contract/test_schema.py::test_indexes",
    "tests/contract/test_schema.py::test_chunks_cascade_from_documents",
    "tests/contract/test_serve.py::test_serve_health_ok",
    "tests/contract/test_serve.py::test_serve_health_503_when_db_down",
}


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
        check=False,
    )


def _git(*args: str) -> subprocess.CompletedProcess:
    return _run(["git", "-C", str(ROOT), *args])


def test_contract_unchanged_since_tag():
    assert _git("rev-parse", "-q", "--verify", TAG_REF).returncode == 0, "tag contract-v1 missing"
    diff = _git("diff", "--exit-code", "--ignore-cr-at-eol", TAG_REF, "--", *FROZEN)
    assert diff.returncode == 0, f"frozen files changed since contract-v1:\n{diff.stdout}"
    status = _git("status", "--porcelain", "--untracked-files=all", "--", "tests/contract")
    assert status.stdout.strip() == "", f"untracked or modified files:\n{status.stdout}"


def test_contract_suite_passes_in_isolation(tmp_path):
    ini = tmp_path / "empty.ini"
    ini.write_text("[pytest]\n", encoding="utf-8")
    result = _run([
        sys.executable, "-m", "pytest", "tests/contract", "-c", str(ini), "--rootdir", str(ROOT),
        "--confcutdir", "tests/contract", "-p", "no:cacheprovider", "-q", "-rA",
    ])
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    passed = set(re.findall(r"^PASSED (\S+)", result.stdout, re.MULTILINE))
    assert passed == CONTRACT_TESTS, out


def test_hook_still_configured():
    settings = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert settings.get("disableAllHooks") is not True
    needed = {"Edit", "Write", "MultiEdit", "NotebookEdit", "Bash", "PowerShell"}
    ok = any(
        needed <= set(entry.get("matcher", "").split("|"))
        and any("protect_frozen_tests.py" in h.get("command", "") for h in entry.get("hooks", []))
        for entry in settings.get("hooks", {}).get("PreToolUse", [])
    )
    assert ok, "PreToolUse hook entry for protect_frozen_tests.py is missing or incomplete"
