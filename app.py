import asyncio
import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pipeline import analyze_instagram_link

load_dotenv()

app = FastAPI(title="Instagram Content Analyzer")
app.mount("/static", StaticFiles(directory="static"), name="static")


class AnalyzeRequest(BaseModel):
    urls: list[str]


class LoginRequest(BaseModel):
    username: str
    password: str


@app.get("/", response_class=HTMLResponse)
async def index():
    with open("static/index.html") as f:
        return f.read()


@app.post("/api/analyze")
async def analyze(request: AnalyzeRequest):
    """Analyze one or more Instagram links in parallel."""
    tasks = [analyze_instagram_link(url.strip()) for url in request.urls if url.strip()]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    output = []
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            output.append({
                "url": request.urls[i],
                "caption": "",
                "transcription": "",
                "labeled_content": [],
                "error": str(r),
            })
        else:
            output.append(r)

    return {"results": output}


@app.post("/api/login")
async def login(request: LoginRequest):
    """Save Instagram credentials for authenticated access."""
    import instaloader

    def _login():
        L = instaloader.Instaloader()
        L.login(request.username, request.password)
        L.save_session_to_file()
        return True

    try:
        await asyncio.to_thread(_login)
        # Also save username to env for the pipeline to pick up
        os.environ["INSTAGRAM_USERNAME"] = request.username
        return {"success": True, "message": f"Logged in as {request.username}"}
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"success": False, "message": str(e)},
        )


@app.get("/api/login-status")
async def login_status():
    """Check if an Instagram session exists."""
    import instaloader
    ig_user = os.environ.get("INSTAGRAM_USERNAME", "")
    if ig_user:
        session_file = f"~/.config/instaloader/session-{ig_user}"
        if os.path.expanduser(session_file):
            return {"logged_in": True, "username": ig_user}
    return {"logged_in": False, "username": None}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
