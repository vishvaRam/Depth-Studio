"""Start the Depth Studio server: ``python run.py`` (port 9632)."""

from __future__ import annotations

import uvicorn

from app.config import HOST, PORT


def main() -> None:
    uvicorn.run("app.main:app", host=HOST, port=PORT, reload=False)


if __name__ == "__main__":
    main()
