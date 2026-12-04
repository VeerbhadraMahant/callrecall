import hashlib
from pathlib import Path

CONTRACT = Path(__file__).parent / "contract"
MANIFEST = CONTRACT / "FROZEN.sha256"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_contract_unchanged():
    listed = dict(reversed(line.split(maxsplit=1)) for line in MANIFEST.read_text().splitlines())
    listed = {name.strip(): h for name, h in listed.items()}
    actual = {
        p.relative_to(CONTRACT).as_posix(): p
        for p in CONTRACT.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p != MANIFEST
    }
    assert set(actual) == set(listed), "tests/contract file set differs from FROZEN.sha256"
    for name, path in actual.items():
        assert _digest(path) == listed[name], f"{name} was modified"
