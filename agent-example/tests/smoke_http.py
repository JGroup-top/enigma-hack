"""Loopback smoke: actual agent.js + Uvicorn + ENIGMA trained on repository seeds."""
import contextlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import uvicorn

from test_billing_rules import profile

from billing_rules import route

ROOT = Path(__file__).resolve().parents[2]


@contextlib.contextmanager
def serve(server):
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=3)


class Stand(BaseHTTPRequestHandler):
    journal = []

    def log_message(self, *_):
        pass

    def do_GET(self):
        token = self.headers.get("Authorization")
        self.journal.append((self.command, self.path, token))
        if self.path != "/profile" or token not in {"Bearer test-unpaid", "Bearer test-regional"}:
            self.send_error(401)
            return
        data = profile(gb=0, unpaid=True, balances=("307",), regional=token == "Bearer test-regional")
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    # All HTTP requests in this test stay on loopback.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(name, None)
    sys.path.insert(0, str(ROOT / "ai-engine"))
    import engine

    os.environ.update(ENGINE_ADMIN_USER="mock-user", ENGINE_ADMIN_PASSWORD="mock-password",
                      ENGINE_CONFIDENCE_THRESHOLD="0")
    engine.MODEL = engine.Classifier(engine.SEEDS)
    phrase = next(x["text"] for x in engine.SEEDS
                  if x["intent_id"] == 1 and route(x["text"])[0] == "clarify" and engine.MODEL.predict([x["text"]])[0]["decision"] == "self"
                  and engine.MODEL.predict([x["text"]])[0]["intentId"] == 1)
    classified = []

    class EngineHandler(engine.Handler):
        def do_POST(self):
            if self.path == "/api/classify":
                classified.append(self.path)
            return super().do_POST()

    with serve(ThreadingHTTPServer(("127.0.0.1", 0), EngineHandler)) as engine_url, \
         serve(ThreadingHTTPServer(("127.0.0.1", 0), Stand)) as stand_url:
        os.environ.update(ENGINE_URL=engine_url, STAND_URL=stand_url)
        import main as agent

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(agent.app, lifespan="off", log_level="error"))
            process = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            process.start()
            try:
                for _ in range(100):
                    if server.started:
                        break
                    time.sleep(.02)
                assert server.started, "Uvicorn did not become ready"
                subprocess.run(
                    ["node", "--input-type=module", "-e", """
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
const source = await readFile(process.argv[1]);
const { runAgent } = await import('data:text/javascript;base64,' + source.toString('base64'));
async function scenario(token) {
  const events = [];
  for await (const event of runAgent({message: process.argv[2], history: [], token})) events.push(event);
  assert.equal(events[0].type, 'status');
  return events.at(-1);
}
const [unpaid, regional] = await Promise.all([scenario('test-unpaid'), scenario('test-regional')]);
assert.equal(unpaid.buttons[0].kind, 'topup');
assert.equal(unpaid.buttons[0].amount, 193.01);
assert.equal(regional.buttons[0].kind, 'link');
assert.match(regional.text, /белые списки/);
""", str(ROOT / "app/src/agent.js"), phrase],
                    env={**os.environ, "REACT_APP_AGENT_URL": f"http://127.0.0.1:{port}/chat"},
                    timeout=20, check=True,
                )
                assert len(classified) == 2, classified
                assert sorted(Stand.journal) == [
                    ("GET", "/profile", "Bearer test-regional"),
                    ("GET", "/profile", "Bearer test-unpaid"),
                ], Stand.journal
            finally:
                server.should_exit = True
                process.join(timeout=5)
    print("OK: JS SSE client -> Uvicorn -> ENIGMA and mocked profiles (193.01 and regional priority)")


if __name__ == "__main__":
    main()
