"""Start and stop Streamlit from an interactive notebook without blocking the kernel."""
from __future__ import annotations

import atexit
from dataclasses import dataclass
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import ProxyHandler, build_opener

from config import get_settings


@dataclass
class AppSession:
    process: subprocess.Popen
    url: str
    port: int

    def stop(self):
        """Stop only the child process created by this notebook."""
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        atexit.unregister(self.stop)


def available_port(preferred):
    """Respect the project setting when free and leave other running apps alone."""
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", preferred))
        except OSError:
            sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def project_python(root, *, colab=False):
    """Isolate the pinned packages from Colab's already-loaded Python libraries."""
    root = Path(root).resolve()
    if not colab:
        return sys.executable
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        raise RuntimeError("Choose a Colab runtime with Python 3.11, 3.12 or 3.13 and rerun setup.")
    # root lives in a new temporary extraction folder. No project venv is uploaded.
    env = root.parent / ".venv"
    python = env / "bin" / "python"
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(env)], check=True)
    print("Preparing project packages in a separate Python environment…", flush=True)
    # Colab provides pip. Using its --python option also works without ensurepip.
    run = subprocess.run([sys.executable, "-m", "pip", "--python", str(python),
                          "install", "--disable-pip-version-check", "-q", "-r", str(root / "requirements.txt")],
                         cwd=root, text=True, capture_output=True)
    if run.returncode:
        raise RuntimeError("Could not install project packages. Check the runtime connection and retry setup.\n"
                           + (run.stderr or run.stdout)[-2200:])
    return str(python)


def run_project(root, python, *arguments, echo=True):
    """Use one interpreter for training, model loading, verification and packaging."""
    result = subprocess.run([str(python), *map(str, arguments)], cwd=root, text=True, capture_output=True)
    if result.returncode:
        print(result.stdout, flush=True)
        raise RuntimeError(f"{arguments[0]} failed.\n" + (result.stderr or result.stdout)[-2600:])
    if echo:
        print(result.stdout.rstrip())
    return result.stdout


def start_app(colab=False, timeout=60, python=sys.executable):
    settings = get_settings(Path(__file__).resolve().parent)
    run_project(settings.root, python, "launch.py", "--check", echo=False)
    port = available_port(settings.port)
    local = f"http://127.0.0.1:{port}"
    url = local
    command = [
        str(python), "-m", "streamlit", "run", str(settings.root / "app.py"),
        "--server.headless=true", "--server.address=127.0.0.1", f"--server.port={port}",
        "--server.fileWatcherType=none", "--browser.gatherUsageStats=false",
    ]
    if colab:
        from google.colab import output
        url = output.eval_js(f"google.colab.kernel.proxyPort({port})")
        parsed = urlparse(url or "")
        if parsed.scheme != "https" or not parsed.hostname:
            raise RuntimeError("Colab did not return a session link. Reconnect the runtime and retry this cell.")
        command.append(f"--browser.serverAddress={parsed.hostname}")

    # Avoid a filled PIPE blocking a long-running server, and keep logs out of the ZIP.
    with tempfile.TemporaryFile(mode="w+b") as log:
        process = subprocess.Popen(command, cwd=settings.root, stdout=log, stderr=subprocess.STDOUT)
        app = AppSession(process, url, port)
        health = build_opener(ProxyHandler({}))
        deadline = time.monotonic() + timeout
        try:
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with health.open(local + "/_stcore/health", timeout=1) as response:
                        if response.status == 200 and response.read().strip() == b"ok" and process.poll() is None:
                            atexit.register(app.stop)
                            return app
                except OSError:
                    pass
                time.sleep(0.25)
            log.seek(0)
            detail = log.read().decode("utf-8", "replace")[-1600:]
            raise RuntimeError("Streamlit did not become ready. Check the setup cell and rerun.\n" + detail)
        except BaseException:
            app.stop()
            raise
