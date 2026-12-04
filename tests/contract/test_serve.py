import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(db_url: str, port: int) -> subprocess.Popen:
    env = {**os.environ, "DATABASE_URL": db_url}
    return subprocess.Popen(
        [sys.executable, "-m", "callrecall", "serve", "--port", str(port)],
        env=env, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _health(proc: subprocess.Popen, port: int) -> httpx.Response:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        assert proc.poll() is None, "server exited early"
        try:
            return httpx.get(f"http://127.0.0.1:{port}/health", timeout=10)
        except httpx.TransportError:
            time.sleep(0.5)
    raise AssertionError("server did not start within 60s")


def _stop(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()


def test_serve_health_ok(migrated_db_url):
    port = _free_port()
    proc = _serve(migrated_db_url, port)
    try:
        resp = _health(proc, port)
    finally:
        _stop(proc)
    body = resp.json()
    assert resp.status_code == 200
    assert body["status"] == "ok" and body["db"] is True


def test_serve_health_503_when_db_down():
    port = _free_port()
    proc = _serve(f"postgresql://callrecall:callrecall@127.0.0.1:{_free_port()}/x", port)
    try:
        resp = _health(proc, port)
    finally:
        _stop(proc)
    assert resp.status_code == 503
