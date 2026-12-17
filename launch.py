"""Single app entry point: python launch.py. Preflight only: python launch.py --check."""
import argparse
import importlib.metadata
import subprocess
import sys

from config import get_settings
from runtime import ArtifactError, load_artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate the packaged app inputs without starting a server")
    args = parser.parse_args()
    try:
        settings = get_settings()
        _, _, summary = load_artifacts(settings.models_dir, settings.output_dir)
        importlib.metadata.version("streamlit")
    except (ValueError, OSError, importlib.metadata.PackageNotFoundError) as exc:
        parser.exit(1, f"Project check failed: {exc}\n")
    print(f"App ready: {summary['customers']:,} customers; {summary['catalogue_size']:,} products.", flush=True)
    print(f"Models: {settings.models_dir}\nOutputs: {settings.output_dir}", flush=True)
    if args.check:
        return
    command = [sys.executable, "-m", "streamlit", "run", str(settings.root / "app.py"),
               f"--server.address={settings.host}", f"--server.port={settings.port}",
               "--server.headless=true"]
    try:
        raise SystemExit(subprocess.call(command, cwd=settings.root))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
