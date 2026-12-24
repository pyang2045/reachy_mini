"""Run the real hook script against a stub bridge."""

import json
import os
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parent.parent / "hooks" / "reachy-buddy-hook.sh"
EVENT = json.dumps({"hook_event_name": "Stop", "session_id": "s1"})

pytestmark = pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("bash", "curl", "jq")),
    reason="the hook needs bash, curl and jq",
)


@pytest.fixture
def bridge():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"active": self.server.active}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            self.server.events.append(self.rfile.read(length).decode())
            self.send_response(200)
            self.end_headers()
            self.server.received.set()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.active, server.events = True, []
    server.received = threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def run_hook(tmp_path):
    reflexive = tmp_path / ".claude" / "hooks" / "reachy-emotion-hook.sh"
    reflexive.parent.mkdir(parents=True)
    reflexive.write_text('#!/bin/bash\ncat > "$HOME/reflexive.json"\n')
    reflexive.chmod(0o755)

    def run(url):
        result = subprocess.run(
            ["bash", str(HOOK)],
            input=EVENT,
            text=True,
            capture_output=True,
            timeout=10,
            env={
                "PATH": os.environ["PATH"],
                "HOME": str(tmp_path),
                "TMPDIR": str(tmp_path),
                "REACHY_BRIDGE_URL": url,
                "NO_PROXY": "127.0.0.1",
            },
        )
        fell_through = tmp_path / "reflexive.json"
        return result, fell_through.read_text() if fell_through.exists() else None

    return run


def test_active_buddy_receives_the_event(bridge, run_hook):
    result, reflexive = run_hook(f"http://127.0.0.1:{bridge.server_port}")

    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
    assert bridge.received.wait(timeout=5)
    assert bridge.events == [EVENT]
    assert reflexive is None


def test_muted_buddy_falls_through_to_the_reflexive_hook(bridge, run_hook):
    bridge.active = False
    result, reflexive = run_hook(f"http://127.0.0.1:{bridge.server_port}")

    assert result.returncode == 0
    assert reflexive == EVENT
    assert bridge.events == []


def test_unreachable_bridge_falls_through_to_the_reflexive_hook(run_hook):
    result, reflexive = run_hook("http://127.0.0.1:1")

    assert result.returncode == 0
    assert reflexive == EVENT


def test_corrupt_cache_is_ignored(bridge, run_hook, tmp_path):
    (tmp_path / "reachy-buddy-active").write_text("garbage yes\n")
    result, reflexive = run_hook(f"http://127.0.0.1:{bridge.server_port}")

    assert (result.returncode, result.stderr) == (0, "")
    assert bridge.received.wait(timeout=5)
    assert reflexive is None
