"""Download the FastAPI English docs corpus (MIT license) into corpus/fastapi/.

Usage:  python corpus/download.py

Equivalent to:
    git clone --depth 1 --filter=blob:none --sparse https://github.com/fastapi/fastapi.git
    cd fastapi
    git sparse-checkout set docs/en/docs/tutorial docs/en/docs/advanced docs_src

The clone itself is not committed (see .gitignore); only this script is.
"""
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/fastapi/fastapi.git"
PATHS = ["docs/en/docs/tutorial", "docs/en/docs/advanced", "docs_src"]


def main() -> None:
    target = Path(__file__).resolve().parent / "fastapi"
    if not target.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "sparse-checkout", "set", *PATHS], check=True)
    commit = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    print(f"corpus ready at {target} (commit {commit})")


if __name__ == "__main__":
    sys.exit(main())
