import asyncio
import logging
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers.admin import router as admin_router
from src.api.routers.discovery import router as discovery_router
from src.api.routers.experiments import router as experiments_router
from src.api.routers.research_curation import router as research_curation_router
from src.api.routers.research_programs import router as research_programs_router
from src.api.routers.reviews import job_service, repository, router
from src.api.routers.scientific_graph import router as scientific_graph_router
from src.api.routers.workspace import router as ws_router
from src.config import get_settings
from src.services.observability import ContextAwareFormatter, reset_request_id, set_request_id
from src.services.worker_runtime import AxiomWorkerRuntime
from src.workers.research_worker import ResearchWorkflowWorker

logger = logging.getLogger("axiom.api")
background_tasks: set[asyncio.Task[object]] = set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    print(f"Starting {settings.app_name} in {settings.app_env} mode")
    worker: AxiomWorkerRuntime | None = None
    if settings.worker_mode == "embedded":
        worker = AxiomWorkerRuntime(repository, job_service, settings)
        await worker.start()

    research_flags = (
        settings.research_graph_enabled,
        settings.research_experiment_assertions_enabled,
        settings.research_corpus_curation_enabled,
        settings.research_discovery_enabled,
    )
    if settings.research_worker_enabled and any(research_flags):
        worker_task = asyncio.create_task(ResearchWorkflowWorker().run_forever())
        background_tasks.add(worker_task)
        worker_task.add_done_callback(background_tasks.discard)

    yield
    print("Shutting down...")
    for task in tuple(background_tasks):
        task.cancel()
    if background_tasks:
        await asyncio.gather(*background_tasks, return_exceptions=True)
    if worker is not None:
        await worker.stop()


app = FastAPI(
    title="Axiom",
    description="Autonomous scientific synthesis and experimental research engine",
    version="0.1.0",
    lifespan=lifespan,
)

LOG_FORMAT = "%(asctime)s %(levelname)-5s [%(name)s] %(context_fields)s%(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: int) -> None:
    """Execute configure logging."""
    formatter = ContextAwareFormatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    loggers = [
        logging.getLogger(),
        logging.getLogger("uvicorn"),
        logging.getLogger("uvicorn.error"),
        logging.getLogger("uvicorn.access"),
    ]
    loggers.extend(
        candidate for candidate in logging.Logger.manager.loggerDict.values() if isinstance(candidate, logging.Logger)
    )
    for configured_logger in loggers:
        if configured_logger.name in {"root", "uvicorn", "uvicorn.error", "uvicorn.access"}:
            configured_logger.setLevel(level)
        for handler in configured_logger.handlers:
            handler.setFormatter(formatter)


settings = get_settings()
log_level = getattr(logging, settings.log_level, logging.INFO)
configure_logging(log_level)

logging.getLogger().setLevel(log_level)
logging.getLogger("src").setLevel(log_level)
origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
origins.extend(
    [
        "http://127.0.0.1:3000",
        "http://localhost:3000",
        "http://127.0.0.1:3001",
        "http://localhost:3001",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    started_at = time.perf_counter()
    request_id = request.headers.get("X-Request-ID") or uuid4().hex
    # Bind for the whole request (async context propagation carries it into
    # every log line emitted by handlers, services and spawned tasks).
    token = set_request_id(request_id)
    try:
        response = await call_next(request)
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started_at) * 1000
        logger.error(
            "request_id=%s method=%s path=%s failed_after_ms=%.1f error_type=%s",
            request_id,
            request.method,
            request.url.path,
            elapsed_ms,
            type(exc).__name__,
        )
        raise
    finally:
        reset_request_id(token)
    elapsed_ms = (time.perf_counter() - started_at) * 1000
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_id=%s method=%s path=%s status=%s latency_ms=%.1f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


app.include_router(router, prefix="/api/v1")
app.include_router(ws_router, prefix="/api/v1")
app.include_router(scientific_graph_router, prefix="/api/v1")
app.include_router(research_curation_router, prefix="/api/v1")
app.include_router(discovery_router, prefix="/api/v1")
app.include_router(experiments_router, prefix="/api/v1")
app.include_router(research_programs_router, prefix="/api/v1")
app.include_router(admin_router, prefix="/api/v1")


@app.get("/health")
async def health():
    return {"status": "ok", "service": "axiom-agent", "env": settings.app_env}
