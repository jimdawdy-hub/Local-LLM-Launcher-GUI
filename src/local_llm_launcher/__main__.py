"""Entry point: `local-llm-launcher` starts the server and opens the browser."""
from __future__ import annotations

import argparse
import threading
import webbrowser

from filelock import FileLock, Timeout


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="local-llm-launcher",
        description="GUI for downloading and launching local LLMs with vLLM, llama.cpp, SGLang, or TGI.",
    )
    parser.add_argument("--port", type=int, default=8765, help="GUI port (default 8765)")
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser")
    parser.add_argument(
        "--allow-host", action="append", default=[], metavar="NAME",
        help="also accept requests addressed to this exact host name, e.g. a "
             "`tailscale serve` address (repeatable; the server still listens "
             "on 127.0.0.1 only)",
    )
    args = parser.parse_args()

    from .registry import APP_DIR

    APP_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = FileLock(APP_DIR / ".launcher.lock", mode=0o600)
    try:
        lock.acquire(timeout=0)
    except Timeout:
        parser.exit(1, f"A launcher is already running for {APP_DIR}.\n")
    try:
        serve(args)
    finally:
        lock.release()


def serve(args: argparse.Namespace) -> None:
    import uvicorn

    from . import app as app_module
    from .api import servers
    from .registry import find_free_port

    port = find_free_port(args.port)
    if port != args.port:
        print(f"Port {args.port} is in use, using {port} instead.")

    servers.start_watchdog()
    url = f"http://127.0.0.1:{port}"
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"Local-LLM-Launcher-GUI running at {url}  (Ctrl+C to quit)")
    def exit_server() -> None:
        server.should_exit = True

    application = app_module.create_app(extra_allowed_hosts=args.allow_host, on_exit=exit_server)
    server = uvicorn.Server(uvicorn.Config(application, host="127.0.0.1", port=port,
                                            log_level="warning", proxy_headers=False))
    server.run()


if __name__ == "__main__":
    main()
