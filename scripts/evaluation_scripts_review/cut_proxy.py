"""Plain-HTTP forwarder to the Nebius endpoint, to simulate a cloud outage by killing it.

Usage: python3 cut_proxy.py <port>   (agent: NEBIUS_BASE_URL=http://127.0.0.1:<port>/v1/)
Forwards method, path, body and the Authorization header; never logs them.
"""
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from nebius_common import BASE_URL

UPSTREAM = BASE_URL.rstrip("/").rsplit("/v1", 1)[0]
http = httpx.Client(timeout=120)


class H(BaseHTTPRequestHandler):
    def _forward(self):
        body = self.rfile.read(int(self.headers.get("content-length", 0) or 0))
        headers = {k: v for k, v in self.headers.items() if k.lower() in ("authorization", "content-type", "accept")}
        r = http.request(self.command, UPSTREAM + self.path, content=body, headers=headers)
        self.send_response(r.status_code)
        self.send_header("content-type", r.headers.get("content-type", "application/json"))
        self.send_header("content-length", str(len(r.content)))
        self.end_headers()
        self.wfile.write(r.content)

    do_POST = do_GET = _forward

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
