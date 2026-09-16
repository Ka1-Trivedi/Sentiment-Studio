from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path so app can be imported cleanly in serverless context
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from werkzeug.middleware.proxy_fix import ProxyFix
from app import app


class VercelPathFix:
    """Normalizes PATH_INFO when Vercel rewrites requests to /api or /api/index."""

    def __init__(self, wsgi_app):
        self.wsgi_app = wsgi_app

    def __call__(self, environ, start_response):
        path = environ.get("PATH_INFO", "")
        for prefix in ("/api/index.py", "/api/index", "/api"):
            if path == prefix:
                environ["PATH_INFO"] = "/"
                break
            elif path.startswith(prefix + "/"):
                environ["PATH_INFO"] = path[len(prefix):]
                break
        return self.wsgi_app(environ, start_response)


# Trust standard proxy headers from Vercel's edge network
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_port=1, x_prefix=1)
# Normalize any rewritten destination paths
app.wsgi_app = VercelPathFix(app.wsgi_app)
