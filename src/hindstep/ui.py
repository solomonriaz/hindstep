"""The timeline: one HTML page, served locally or written to a file."""

from __future__ import annotations

import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path

from .store import Run, encode
from .why import find_spikes


def _all(folder: Path) -> list[dict]:
    found = []
    for path in sorted(folder.glob("*.json"), key=lambda p: int(p.stem)):
        found.append({"name": path.stem, **json.loads(path.read_text())})
    return found


def collect(run: Run) -> dict:
    steps = sorted(run.begins)
    ends = [run.ends.get(s, {}) for s in steps]
    return {
        "run": run.dir.name,
        "script": Path(run.meta["script"] or "?").name,
        "torch": run.meta["torch"],
        "step": steps,
        "loss": [e.get("loss") for e in ends],
        "grad_norm": [e.get("grad_norm") for e in ends],
        "lr": [e.get("lr") for e in ends],
        "ids": [run.begins[s].get("ids") for s in steps] if len(steps) <= 20_000 else None,
        "checkpoints": [c["step"] for c in run.checkpoints],
        "spikes": find_spikes(run),
        "why": _all(run.dir / "why"),
        "forks": _all(run.dir / "forks"),
    }


def page(run: Run) -> str:
    # "<" cannot end the script element early once it is escaped.
    data = json.dumps(encode(collect(run)), separators=(",", ":")).replace("<", "\\u003c")
    html = resources.files("hindstep").joinpath("timeline.html").read_text(encoding="utf-8")
    return html.replace("__DATA__", data)


def make_server(run: Run, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Refuse other names for this address, so that no website can read the page.
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            if host not in ("127.0.0.1", "localhost"):
                return self.send_error(403)
            if self.path != "/":
                return self.send_error(404)
            body = page(Run(run.dir)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(run: Run, port: int, no_browser: bool) -> None:
    server = make_server(run, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"run {run.dir.name} at {url} (ctrl-c to stop)", file=sys.stderr)
    if not no_browser:
        webbrowser.open(url)
    server.serve_forever()
