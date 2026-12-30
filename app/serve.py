"""Serve the app on this computer: python app/serve.py [port]. Bound to localhost; browsers only allow the microphone on localhost or HTTPS."""
import http.server, functools, sys
from pathlib import Path
class H(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".webmanifest": "application/manifest+json"}
    def log_message(self, *a): pass
def server(port): return http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(H, directory=str(Path(__file__).parent / "www")))
if __name__ == "__main__": p = int(sys.argv[1]) if len(sys.argv) > 1 else 8606; print(f"MotorNote: http://localhost:{p}"); server(p).serve_forever()
