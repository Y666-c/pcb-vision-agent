"""Launch entry point for the PCB-Vision-Agent Industrial AOI Web Workbench.

Starts the FastAPI + standalone dark-tech single-page web app on http://127.0.0.1:7860.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.server import app, create_app  # noqa: F401


def main() -> None:
    host = os.environ.get("PCB_DEMO_HOST", "127.0.0.1")
    port = int(os.environ.get("PCB_DEMO_PORT", "7860"))
    print(f"[PCB-Vision-Agent] Industrial AOI Workbench running at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
