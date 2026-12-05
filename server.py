"""Local and container HTTP server entrypoint for the Trace AI Learning Companion."""

from __future__ import annotations

import os
from http.server import ThreadingHTTPServer

from tutor.http_app import TutorHTTPHandler


def main() -> None:
    """Start the multi-threaded HTTP server using PORT/HOST environment variables."""
    port_env = os.getenv("PORT", "").strip()
    port = int(port_env) if port_env else 8000
    default_host = "0.0.0.0" if port_env else "127.0.0.1"
    host = os.getenv("HOST", default_host).strip() or default_host

    print(f"Trace AI Learning Companion listening on http://{host}:{port}", flush=True)
    server = ThreadingHTTPServer((host, port), TutorHTTPHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
