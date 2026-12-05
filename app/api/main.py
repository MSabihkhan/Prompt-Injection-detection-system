"""FastAPI app: loads the champion detector once at startup, serves predict/classify/drift/health
plus a minimal demo page. Every API call is logged to stdout and `api_requests` (monitoring.py).

Run (from repo root):
    uvicorn app.api.main:app --reload
Env (read from .env in the repo root if present, via python-dotenv):
    PROMPTGUARD_MODEL   registry ref or local dir (default: champion)
    PROMPTGUARD_API_KEY required in X-API-Key header if set; unset disables auth (dev only)
    SUPABASE_URL / SUPABASE_KEY  storage for predictions/drift_runs/feedback; local files if unset
    PROMPTGUARD_JUDGE=1 (+ OPENROUTER_API_KEY)  LLM judge writes disagreements to feedback (see judge.py)
"""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads .env into os.environ; must run before reading env vars below or in
                # auth (read at import time, not request time)

from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates

from . import auth
from .judge import get_judge
from .monitoring import log_requests
from .routes import router
from .store import get_store

logger = logging.getLogger("promptguard.api")
_pg_root = logging.getLogger("promptguard")
if not _pg_root.handlers:  # uvicorn doesn't configure app loggers; send ours to stdout (Azure log stream)
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    _pg_root.addHandler(_handler)
    _pg_root.setLevel(logging.INFO)

MODEL_NAME = "prompt-injection-detector"
MODEL_REF = os.environ.get("PROMPTGUARD_MODEL") or "champion"  # blank .env value counts as unset
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_name = MODEL_NAME
    app.state.store = get_store()
    app.state.judge = get_judge()  # None unless PROMPTGUARD_JUDGE=1
    if os.environ.get("PROMPTGUARD_SKIP_MODEL_LOAD") == "1":
        # Tests set this and inject their own stub detector; avoids a real registry round-trip
        # (DagsHub is the only registry — no local fallback to load instead).
        app.state.detector = None
    else:
        try:
            import sys

            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # app/ for `inference`
            from inference import Detector

            app.state.detector = Detector.load(MODEL_REF)
            logger.info("Loaded detector %s (version=%s)", MODEL_REF, app.state.detector.meta.get("version"))
        except Exception:
            # Service still starts so /health reports the problem instead of crashing the container.
            app.state.detector = None
            logger.exception("Failed to load detector '%s'; /classify will be unavailable", MODEL_REF)
    yield


app = FastAPI(title="PromptGuard", lifespan=lifespan)
app.middleware("http")(log_requests)
app.include_router(router)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/")
def demo(request: Request):
    # The key field shows only when auth is on; the key is typed by the user, never embedded in the page.
    return templates.TemplateResponse(request, "index.html", {"model_name": MODEL_NAME,
                                                              "auth_required": auth.API_KEY is not None})
