"""Verify the delivered project: python verify_project.py. Saves actual check evidence."""
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

from config import get_settings
from runtime import load_artifacts
from shopper import sha256


def main():
    settings = get_settings()
    target = settings.output_dir / "verification"
    target.mkdir(parents=True, exist_ok=True)
    status = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
              "application_entrypoint": "app.py", "launch_command": "python launch.py",
              "public_deployment_verified": False, "mac_browser_verified": False}
    started = time.perf_counter()
    try:
        _, _, summary = load_artifacts(settings.models_dir, settings.output_dir)
        if not settings.data_path.is_file() or sha256(settings.data_path) != summary["source_sha256"]:
            raise ValueError("The supplied dataset is missing or does not match the trained run.")
        status["artifact_and_data_integrity"] = "passed"
        result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                                cwd=settings.root, capture_output=True, text=True)
        log = result.stdout + result.stderr
        (target / "tests_run.txt").write_text(log, encoding="utf-8")
        match = re.search(r"Ran (\d+) tests", log)
        count = int(match[1]) if match else 0
        passed = result.returncode == 0 and count > 0
        status.update({"tests_passed": passed, "tests_run": count,
                       "streamlit": importlib.metadata.version("streamlit"), "verified": passed})
        if not count:
            status["error"] = "No test cases ran. Extract the complete tests folder and rerun verification."
        print(log)
    except Exception as exc:
        status.update({"verified": False, "error_type": type(exc).__name__, "error": str(exc)})
    status["duration_seconds"] = round(time.perf_counter() - started, 2)
    (target / "verification_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))
    raise SystemExit(0 if status["verified"] else 1)


if __name__ == "__main__":
    main()
