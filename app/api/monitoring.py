"""Request monitoring: one structured log line + one `api_requests` row per API call
(method, path, status code, latency). Grafana charts request rate, error rate and latency from it.
/health and the demo page are skipped: Azure's health probes would drown out real traffic.
"""
import asyncio
import json
import logging
import time

from fastapi import Request
from starlette.background import BackgroundTask, BackgroundTasks

LOGGED_PATHS = {"/predict", "/classify", "/classify/batch", "/drift"}

access_log = logging.getLogger("promptguard.access")
logger = logging.getLogger("promptguard.api")


def _record(store, row: dict) -> None:
    try:
        store.insert("api_requests", [row])
    except Exception:
        logger.exception("Failed to record request metrics")


async def log_requests(request: Request, call_next):
    if request.url.path not in LOGGED_PATHS:
        return await call_next(request)

    t0 = time.perf_counter()
    status = 500  # stays 500 if the endpoint raises
    response = None
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        row = {"method": request.method, "path": request.url.path, "status_code": status,
               "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
        access_log.info(json.dumps(row))
        task = BackgroundTask(_record, request.app.state.store, row)
        if response is None:  # unhandled error: no response to attach to, so record off-thread
            asyncio.get_running_loop().run_in_executor(None, _record, request.app.state.store, row)
        elif response.background is None:
            response.background = task  # runs after the response is sent; adds no latency
        else:
            tasks = BackgroundTasks([response.background, task])
            response.background = tasks