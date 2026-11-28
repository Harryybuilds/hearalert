"""
server.py — tiny local web server for testing HearAlert on a laptop.

Browsers only load WebAssembly when the .wasm file is served with the
MIME type "application/wasm", which some default servers do not set.

Usage (from this folder):
    python3 server.py          (or: python3 server.py 9000)
then open http://localhost:8082 in Chrome.

Note: phones cannot use the microphone over plain http:// to a laptop's
IP address. To test on the phone, host the folder over HTTPS instead
(see README.md: GitHub Pages or Netlify Drop).
"""

import http.server
import socketserver
import sys

# Optional port argument: python3 server.py 9000
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8082


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".js": "application/javascript",
    }


socketserver.TCPServer.allow_reuse_address = True  # allow quick restarts

with socketserver.TCPServer(("", PORT), Handler) as httpd:
    print(f"Serving HearAlert at http://localhost:{PORT}")
    httpd.serve_forever()
