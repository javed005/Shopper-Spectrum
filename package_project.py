"""Create a complete submission ZIP: python package_project.py [--output /path/project.zip]."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
EXCLUDED_DIRS = {".venv", "venv", ".git", "__pycache__", ".ipynb_checkpoints", ".pytest_cache", ".cache", ".ipython", "node_modules"}


def package_project(destination):
    destination = Path(destination).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.rglob("*")):
            relative = path.relative_to(ROOT)
            if not path.is_file() or path.is_symlink() or path.resolve() == destination:
                continue
            if EXCLUDED_DIRS.intersection(relative.parts):
                continue
            if path.name in {".env", ".DS_Store", "secrets.toml"} or path.suffix.lower() in {".pyc", ".pyo", ".zip", ".pem", ".key"}:
                continue
            if path.name.startswith(".env.") and path.name != ".env.example":
                continue
            archive.write(path, Path("Shopper_Spectrum_Project") / relative)
            count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT.parent / "Shopper_Spectrum_Complete_Project.zip"))
    args = parser.parse_args()
    count = package_project(args.output)
    print(f"Project ZIP: {Path(args.output).resolve()} ({count} files)")
