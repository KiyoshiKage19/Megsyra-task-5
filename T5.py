from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import importlib.util
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field


# --- Environment-Based Configuration ---

def load_dotenv_if_present(env_path: str | Path = ".env") -> None:
    path = Path(env_path)
    if not path.exists() or not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class AppSettings:
    env: str
    host: str
    port: int
    log_level: str
    admin_api_key: str
    reader_api_key: str
    service_name: str = "secure_orders_backend"

    @classmethod
    def from_env(cls) -> "AppSettings":
        load_dotenv_if_present()
        env = os.getenv("APP_ENV", "development").strip().lower()
        host = os.getenv("APP_HOST", "127.0.0.1").strip()
        port_raw = os.getenv("APP_PORT", "8000").strip()
        log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper()

        # Default dev keys are provided only so the script runs out-of-the-box;
        # override via environment variables or .env in staging/production.
        admin_key = os.getenv("ADMIN_API_KEY", "dev-admin-key-change-me").strip()
        reader_key = os.getenv("READER_API_KEY", "dev-reader-key-change-me").strip()

        try:
            port = int(port_raw)
            if not (1 <= port <= 65535):
                raise ValueError("Port out of range")
        except ValueError as exc:
            raise ValueError(f"Invalid APP_PORT '{port_raw}': must be between 1 and 65535") from exc

        if env in {"prod", "production"} and (
            len(admin_key) < 16
            or len(reader_key) < 16
            or "change-me" in admin_key
            or "change-me" in reader_key
        ):
            raise ValueError("In production (APP_ENV=production), strong ADMIN_API_KEY and READER_API_KEY values are required.")

        return cls(
            env=env,
            host=host,
            port=port,
            log_level=log_level,
            admin_api_key=admin_key,
            reader_api_key=reader_key,
        )


# --- Structured Logging ---

class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for attr in ("request_id", "method", "path", "status_code", "duration_ms", "client_role", "error_code"):
            value = getattr(record, attr, None)
            if value is not None:
                payload[attr] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level_name: str) -> logging.Logger:
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    root_logger.addHandler(handler)
    root_logger.setLevel(getattr(logging, level_name, logging.INFO))
    return logging.getLogger("secure_backend")


# --- Domain Models & Error Schemas ---

class ErrorDetail(BaseModel):
    field: str | None = None
    reason: str


class ErrorEnvelope(BaseModel):
    error_code: str
    message: str
    request_id: str
    timestamp: datetime
    details: list[ErrorDetail] | None = None


class SecureNoteCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(..., min_length=3, max_length=120, examples=["Q1 Security Audit"])
    content: str = Field(..., min_length=1, max_length=4000, examples=["Rotate service tokens every 90 days."])
    classification: str = Field(
        default="internal",
        pattern=r"^(public|internal|restricted)$",
        examples=["internal"],
    )


class SecureNoteResponse(BaseModel):
    note_id: str
    title: str
    content: str
    classification: str
    created_by_role: str
    created_at: datetime


class DomainConflictError(Exception):
    def __init__(self, error_code: str, message: str, status_code: int = status.HTTP_409_CONFLICT) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.status_code = status_code


# --- Authentication & Authorization ---

@dataclass(frozen=True)
class Principal:
    role: str  # "reader" | "admin"
    key_fingerprint: str


def _fingerprint(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:10]


def authenticate_request(
    request: Request,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> Principal:
    settings: AppSettings = request.app.state.settings
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    if hmac.compare_digest(x_api_key, settings.admin_api_key):
        principal = Principal(role="admin", key_fingerprint=_fingerprint(x_api_key))
    elif hmac.compare_digest(x_api_key, settings.reader_api_key):
        principal = Principal(role="reader", key_fingerprint=_fingerprint(x_api_key))
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    request.state.principal = principal
    return principal


def require_admin(principal: Annotated[Principal, Depends(authenticate_request)]) -> Principal:
    if principal.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges are required for this operation.",
        )
    return principal


ReaderDep = Annotated[Principal, Depends(authenticate_request)]
AdminDep = Annotated[Principal, Depends(require_admin)]


# --- Service Store ---

class SecureNoteStore:
    def __init__(self) -> None:
        self._notes: dict[str, SecureNoteResponse] = {}

    def create(self, payload: SecureNoteCreate, actor: Principal) -> SecureNoteResponse:
        normalized_key = payload.title.lower()
        for existing in self._notes.values():
            if existing.title.lower() == normalized_key:
                raise DomainConflictError(
                    error_code="duplicate_title",
                    message=f"A note with title '{payload.title}' already exists.",
                    status_code=status.HTTP_409_CONFLICT,
                )

        note = SecureNoteResponse(
            note_id=f"NOTE-{uuid4().hex[:8].upper()}",
            title=payload.title,
            content=payload.content,
            classification=payload.classification,
            created_by_role=actor.role,
            created_at=datetime.now(timezone.utc),
        )
        self._notes[note.note_id] = note
        return note

    def list_notes(self, actor: Principal) -> list[SecureNoteResponse]:
        if actor.role == "admin":
            return list(self._notes.values())
        return [n for n in self._notes.values() if n.classification != "restricted"]

    def delete(self, note_id: str) -> bool:
        return self._notes.pop(note_id, None) is not None


# --- Lifespan & App Setup ---

settings = AppSettings.from_env()
logger = configure_logging(settings.log_level)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = settings
    app.state.store = SecureNoteStore()
    logger.info(
        "Service started",
        extra={"path": "/health", "status_code": 200},
    )
    try:
        yield
    finally:
        app.state.store._notes.clear()
        logger.info("Service stopped")


app = FastAPI(
    title="Secure Backend Service",
    version="1.0.0",
    description="Backend service featuring env-based config, constant-time API key auth, JSON logging, and centralized error handling.",
    lifespan=lifespan,
)


def _get_request_id(request: Request) -> str:
    req_id = getattr(request.state, "request_id", None)
    if not req_id:
        req_id = uuid4().hex[:12]
        request.state.request_id = req_id
    return req_id


def _build_error_response(
    request: Request,
    status_code: int,
    error_code: str,
    message: str,
    details: list[ErrorDetail] | None = None,
) -> JSONResponse:
    req_id = _get_request_id(request)
    envelope = ErrorEnvelope(
        error_code=error_code,
        message=message,
        request_id=req_id,
        timestamp=datetime.now(timezone.utc),
        details=details,
    )
    return JSONResponse(
        status_code=status_code,
        content=envelope.model_dump(mode="json"),
        headers={"X-Request-ID": req_id},
    )


# --- Middleware (Correlation ID & Structured Request Logging) ---

@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid4().hex[:12]
    request.state.request_id = req_id
    start = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception as exc:
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        principal: Principal | None = getattr(request.state, "principal", None)
        logger.exception(
            "Unhandled exception during request",
            extra={
                "request_id": req_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": status.HTTP_500_INTERNAL_SERVER_ERROR,
                "duration_ms": duration_ms,
                "client_role": principal.role if principal else "anonymous",
                "error_code": "internal_server_error",
            },
        )
        return _build_error_response(
            request=request,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="internal_server_error",
            message="An unexpected internal error occurred.",
        )

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    principal = getattr(request.state, "principal", None)
    response.headers["X-Request-ID"] = req_id

    log_fn = logger.warning if response.status_code >= 400 else logger.info
    log_fn(
        "HTTP request completed",
        extra={
            "request_id": req_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": duration_ms,
            "client_role": principal.role if principal else "anonymous",
        },
    )
    return response


# --- Centralized Exception Handlers ---

@app.exception_handler(DomainConflictError)
async def domain_conflict_handler(request: Request, exc: DomainConflictError) -> JSONResponse:
    return _build_error_response(
        request=request,
        status_code=exc.status_code,
        error_code=exc.error_code,
        message=exc.message,
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    details = [
        ErrorDetail(
            field=".".join(str(part) for part in err.get("loc", []) if part != "body"),
            reason=err.get("msg", "Invalid value"),
        )
        for err in exc.errors()
    ]
    return _build_error_response(
        request=request,
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        error_code="validation_error",
        message="Request validation failed.",
        details=details,
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    code_map = {
        401: "unauthorized",
        403: "forbidden",
        404: "not_found",
    }
    error_code = code_map.get(exc.status_code, f"http_{exc.status_code}")
    message = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return _build_error_response(
        request=request,
        status_code=exc.status_code,
        error_code=error_code,
        message=message,
    )


# --- Routes ---

@app.get("/health", tags=["System"])
async def health(request: Request) -> dict[str, str]:
    cfg: AppSettings = request.app.state.settings
    return {"status": "ok", "environment": cfg.env, "service": cfg.service_name}


@app.get("/api/v1/notes", response_model=list[SecureNoteResponse], tags=["Notes"])
async def list_notes(request: Request, principal: ReaderDep) -> list[SecureNoteResponse]:
    store: SecureNoteStore = request.app.state.store
    return store.list_notes(principal)


@app.post(
    "/api/v1/notes",
    response_model=SecureNoteResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Notes"],
)
async def create_note(
    payload: SecureNoteCreate,
    request: Request,
    principal: AdminDep,
) -> SecureNoteResponse:
    store: SecureNoteStore = request.app.state.store
    return store.create(payload, principal)


@app.delete("/api/v1/notes/{note_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Notes"])
async def delete_note(note_id: str, request: Request, principal: AdminDep) -> None:
    store: SecureNoteStore = request.app.state.store
    if not store.delete(note_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Note '{note_id}' not found.")


def _ensure_dependencies() -> None:
    required = ["fastapi", "uvicorn", "pydantic"]
    missing = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


if __name__ == "__main__":
    _ensure_dependencies()
    import uvicorn

    uvicorn.run("secure_backend:app", host=settings.host, port=settings.port, reload=settings.env == "development")