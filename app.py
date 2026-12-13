"""Local web entry point for the RAGNEXUS workspace."""

from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from frontend.api import router

WEB_DIR = Path(__file__).resolve().parent / "frontend" / "web"

app = FastAPI(title="RAGNEXUS")
app.include_router(router)
app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
