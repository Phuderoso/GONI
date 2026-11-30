"""Run the latest recommended GONI worker (v0.7).

Versioned scripts live in ``versions/``. ``goni_v0.2.py`` at the repository
root is the original file and is left unchanged so existing links keep
working. Portuguese sources are under ``pt-BR/``.
"""

import runpy
from pathlib import Path

LATEST = Path(__file__).resolve().parent / "versions" / "goni_v0.7.py"


if __name__ == "__main__":
    runpy.run_path(str(LATEST), run_name="__main__")
