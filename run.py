"""Run FuzzDL backend and frontend together with one command."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT_DIR / "frontend"

IS_WINDOWS = os.name == "nt"

# ANSI colors.
CYAN = "\033[96m"
YELLOW = "\033[93m"
RED = "\033[91m"
RESET = "\033[0m"


def _supports_color() -> bool:
    return sys.stdout.isatty()


def _colorize(text: str, color: str) -> str:
    if not _supports_color():
        return text
    return f"{color}{text}{RESET}"


def _stream_pipe(
    pipe,
    tag: str,
    color: str,
    stream_name: str,
    lock: threading.Lock,
) -> None:
    """Forward child process output to parent terminal in real-time."""
    try:
        for line in iter(pipe.readline, ""):
            if not line:
                break
            prefix = _colorize(f"[{tag}]", color)
            if stream_name == "STDERR":
                prefix = f"{prefix}{_colorize('[ERR]', RED)}"
            with lock:
                print(f"{prefix} {line.rstrip()}", flush=True)
    finally:
        pipe.close()


def _spawn_process(command: list[str], cwd: Path) -> subprocess.Popen:
    kwargs: dict[str, object] = {
        "cwd": str(cwd),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "bufsize": 1,
    }

    if IS_WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True

    return subprocess.Popen(command, **kwargs)


def _terminate_process_tree(proc: subprocess.Popen, tag: str) -> None:
    """Terminate process and descendants safely on each platform."""
    if proc.poll() is not None:
        return

    try:
        if IS_WINDOWS:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass


def main() -> int:
    log_lock = threading.Lock()

    backend_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "server:app",
        "--host",
        "0.0.0.0",
        "--port",
        "8080",
        "--reload",
    ]

    npm_executable = "npm.cmd" if IS_WINDOWS else "npm"
    frontend_cmd = [npm_executable, "run", "dev"]

    print(_colorize("[SYSTEM] Starting backend...", CYAN), flush=True)
    backend_proc = _spawn_process(backend_cmd, ROOT_DIR)

    print(_colorize("[SYSTEM] Starting frontend...", YELLOW), flush=True)
    frontend_proc = _spawn_process(frontend_cmd, FRONTEND_DIR)

    threads: list[threading.Thread] = []
    streams = [
        (backend_proc, "BACKEND", CYAN),
        (frontend_proc, "FRONTEND", YELLOW),
    ]

    for proc, tag, color in streams:
        t_out = threading.Thread(
            target=_stream_pipe,
            args=(proc.stdout, tag, color, "STDOUT", log_lock),
            daemon=True,
        )
        t_err = threading.Thread(
            target=_stream_pipe,
            args=(proc.stderr, tag, color, "STDERR", log_lock),
            daemon=True,
        )
        t_out.start()
        t_err.start()
        threads.extend([t_out, t_err])

    print(
        _colorize(
            "[SYSTEM] FuzzDL is running. Press Ctrl+C to stop backend and frontend.",
            CYAN,
        ),
        flush=True,
    )

    exit_code = 0
    try:
        while True:
            backend_status = backend_proc.poll()
            frontend_status = frontend_proc.poll()
            if backend_status is not None or frontend_status is not None:
                if backend_status not in (None, 0):
                    exit_code = backend_status
                if frontend_status not in (None, 0):
                    exit_code = frontend_status
                break
            threading.Event().wait(0.2)
    except KeyboardInterrupt:
        with log_lock:
            print(_colorize("\n[SYSTEM] Ctrl+C received. Shutting down...", RED), flush=True)
    finally:
        _terminate_process_tree(backend_proc, "BACKEND")
        _terminate_process_tree(frontend_proc, "FRONTEND")

        try:
            backend_proc.wait(timeout=5)
        except Exception:
            pass
        try:
            frontend_proc.wait(timeout=5)
        except Exception:
            pass

        for t in threads:
            t.join(timeout=1)

        print(_colorize("[SYSTEM] Shutdown complete.", RED), flush=True)

    return int(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
