import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, db_url: str):
        self.port = _free_port()
        self.log = tempfile.TemporaryFile()  # noqa: SIM115
        env = {**os.environ, "DATABASE_URL": db_url}
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "callrecall", "serve", "--port", str(self.port)],
            env=env, cwd=ROOT, stdout=self.log, stderr=subprocess.STDOUT,
        )

    def tail(self) -> str:
        self.log.seek(0)
        lines = self.log.read().decode("utf-8", errors="replace").splitlines()
        return "\n".join(lines[-40:])

    def poll_health(self, *, until_status: int | None, timeout: float) -> httpx.Response:
        """Return the first response (until_status None) or the first with that status."""
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            assert self.proc.poll() is None, f"server exited early\n{self.tail()}"
            try:
                last = httpx.get(f"http://127.0.0.1:{self.port}/health", timeout=10)
                if until_status is None or last.status_code == until_status:
                    return last
            except httpx.TransportError:
                pass
            time.sleep(0.5)
        raise AssertionError(f"no matching /health response in {timeout}s (last={last})\n{self.tail()}")

    def stop(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def test_serve_health_ok(migrated_db_url):
    server = Server(migrated_db_url)
    try:
        resp = server.poll_health(until_status=200, timeout=180)
        body = resp.json()
        assert body["status"] == "ok" and body["db"] is True, server.tail()
    finally:
        server.stop()


def test_serve_health_503_when_db_down():
    server = Server(f"postgresql://callrecall:callrecall@127.0.0.1:{_free_port()}/x")
    try:
        resp = server.poll_health(until_status=None, timeout=180)
        assert resp.status_code == 503, server.tail()
    finally:
        server.stop()
