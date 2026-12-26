import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from . import SPACE
from .encoder import MODEL, Encoder


def server(encoder, port=0):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data):
            body = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                return self.send_error(404)
            self.reply(200, {"embedding_space": SPACE})

        def do_POST(self):
            if self.path != "/embed":
                return self.send_error(404)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1048576:
                    return self.send_error(413)
                texts = json.loads(self.rfile.read(size))["texts"]
                if (
                    not isinstance(texts, list)
                    or not 1 <= len(texts) <= 64
                    or not all(isinstance(t, str) and t.strip() for t in texts)
                ):
                    raise ValueError()
            except (ValueError, KeyError, TypeError):
                return self.send_error(400)
            try:
                vectors = encoder.queries(texts).tolist()
            except Exception:
                return self.send_error(500)
            self.reply(200, {"vectors": vectors})

    return HTTPServer(("127.0.0.1", port), Handler)


def serve(device=None, model=MODEL, port=0):
    with server(Encoder(device, model, text_only=True), port) as http:
        print(f"http://127.0.0.1:{http.server_port}", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
