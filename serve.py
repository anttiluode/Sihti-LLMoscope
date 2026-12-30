from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json
from scope import Scope

root = Path(__file__).parent
addr = "127.0.0.1:8765"


class API(BaseHTTPRequestHandler):
    def send(self, mime, payload, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.headers.get("Host") != addr or self.path not in (
            "/",
            "/index.html",
            "/demo.js",
            "/lab.js",
        ):
            return self.send_error(404)
        name = self.path[1:] or "index.html"
        self.send(
            "text/javascript" if name.endswith(".js") else "text/html",
            (root / name).read_bytes(),
        )

    def do_POST(self):
        if (
            self.path != "/run"
            or self.headers.get("Host") != addr
            or self.headers.get("Origin", "http://" + addr) != "http://" + addr
            or self.headers.get_content_type() != "application/json"
        ):
            return self.send_error(403)
        try:
            n = int(self.headers["Content-Length"])
            if not 0 < n < 8192:
                raise ValueError("Invalid request length")
            cfg = json.loads(self.rfile.read(n))
            if len(cfg.get("prompt", "")) > 500:
                raise ValueError("Maximum prompt length 500")
            self.send(
                "application/json",
                json.dumps(scope.run(**cfg), allow_nan=False).encode(),
            )
        except Exception as e:
            self.send("application/json", json.dumps({"error": repr(e)}).encode(), 400)


if __name__ == "__main__":
    scope = Scope()
    print("Ready at http://" + addr, flush=True)
    HTTPServer(("127.0.0.1", 8765), API).serve_forever()
