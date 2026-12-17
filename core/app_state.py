"""
Gran Sabio LLM Engine - Advanced Content Generation API
=====================================================

A sophisticated content generation engine that uses multiple AI models
for generation, multi-layer QA evaluation, and consensus-based approval.

Features:
- Multi-provider AI support (GPT, Claude, Gemini)
- Multi-layer QA evaluation system
- Deal-breaker detection for critical issues
- Gran Sabio escalation for conflict resolution
- Verbose progress tracking
- Flexible content type support

Author: Gran Sabio LLM Team
Version: 1.0.0
"""

import asyncio
import logging
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, TypeVar

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.middleware.gzip import GZipMiddleware

# Use optimized JSON (3.6x faster than standard json)
import json_utils as json
from content_events import (
    CONTENT_STATUSES,
    ContentStatus,
    SessionPhase,
    Visibility,
)
from debug_logger import (
    DebuggerPersistenceError,
    DebugLogger,
    get_debug_logger,
    shutdown_debug_logger,
)
from runtime_logging import bootstrap_logging, close_runtime_logging
from services.runtime_console import set_console_phase

from .generation.results import attach_usage_metadata
from .request_errors import request_validation_error_response
from .state import session_store

# Also covers embedded ASGI users that import core without main.py.
bootstrap_logging()

# Silence noisy third-party loggers to avoid cluttering output
# This prevents low-level HTTP connection logs from httpcore, httpx, etc.
_noisy_loggers = [
    'httpcore',
    'httpcore.connection',
    'httpcore.http11',
    'httpcore.http2',
    'httpx',
    'urllib3',
    'urllib3.connectionpool',
    'openai._base_client',
    'anthropic._base_client',
    'google.auth',
    'google.auth.transport',
    'googleapiclient',
    'aiosqlite',
]
for _logger_name in _noisy_loggers:
    logging.getLogger(_logger_name).setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

TRUTHY_ENV_VALUES = {"1", "true", "yes", "on"}
FILE_LOGGING_ENV_VAR = "GRANSABIO_FILE_LOGGING"
FORCE_VERBOSE_ENV_VAR = "GRANSABIO_FORCE_VERBOSE"
FORCE_EXTRA_VERBOSE_ENV_VAR = "GRANSABIO_FORCE_EXTRA_VERBOSE"

from ai_service import get_ai_service
from analysis_router import router as analysis_router
from attachments_router import router as attachments_router
from config import config
from consensus_engine import ConsensusEngine
from deal_breaker_tracker import get_tracker
from feedback_memory import get_feedback_manager, initialize_feedback_system, shutdown_feedback_system
from gran_sabio import GranSabioEngine
from models import (
    GenerationStatus,
)
from qa_engine import QAEngine
from services.attachment_manager import (
    ResolvedAttachment,
)
from template_compat import enable_template_response_compat

from .cancellation import CancelMode, cancellation_registry

T = TypeVar("T")

app = FastAPI(
    title="Gran Sabio LLM Engine",
    description="Advanced Content Generation API with Multi-Layer QA",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Validation errors echo the rejected input; NaN/Infinity would otherwise turn the
# 422 into a 500 (security review 2026-11-07, S-12).
app.add_exception_handler(RequestValidationError, request_validation_error_response)

# Add GZip compression middleware (compresses responses > 1000 bytes)
app.add_middleware(GZipMiddleware, minimum_size=1000)

# Add IP filter middleware (restricts access to internal networks only)
# This provides temporary protection until user authentication is implemented
# See core/security.py for configuration and allowed networks
from .security import (
    CrossSiteRequestGuardMiddleware,
    IPFilterMiddleware,
    RequestBodyLimitMiddleware,
    SecurityHeadersMiddleware,
)

# Reject oversized request bodies before parsing (audit API-02)
app.add_middleware(
    RequestBodyLimitMiddleware,
    attachment_max_bytes=max(config.ATTACHMENTS.max_size_bytes, config.ATTACHMENTS.max_audio_size_bytes),
)
# Starlette prepends middleware: reject prohibited clients before reading a body.
app.add_middleware(CrossSiteRequestGuardMiddleware)
app.add_middleware(IPFilterMiddleware)
# Outermost: security headers on every response, including early rejections (audit FE-03)
app.add_middleware(SecurityHeadersMiddleware)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")
# Mount documentation fragments for SPA loading
app.mount("/templates/docs", StaticFiles(directory="templates/docs"), name="docs")

# Routers
app.include_router(attachments_router)
app.include_router(analysis_router)

# Smart Edit routes
from smart_edit.router import router as smart_edit_router

app.include_router(smart_edit_router, prefix="/smart-edit")

# Monitor routes
from .local_resource_routes import router as local_resource_router
from .monitor_routes import router as monitor_router
from .personal_subscription_routes import router as personal_subscription_router

app.include_router(monitor_router)
app.include_router(local_resource_router)
app.include_router(personal_subscription_router)

# Templates
templates = enable_template_response_compat(Jinja2Templates(directory="templates"))

# Global services - initialized lazily to avoid event loop issues
ai_service = None
qa_engine = None
consensus_engine = None
gran_sabio = None
debug_logger: Optional[DebugLogger] = None

def _ensure_services():
    """Initialize services lazily when needed (within async context)"""
    global ai_service, qa_engine, consensus_engine, gran_sabio
    if ai_service is None:
        ai_service = get_ai_service()
        qa_engine = QAEngine(ai_service=ai_service)
        consensus_engine = ConsensusEngine(ai_service=ai_service)
        # GranSabioEngine is a process-wide singleton, so session context is
        # not available at construction time. Pass ``tool_event_callback=None``
        # here — the feature degrades gracefully (no live ``/stream/project``
        # events for GranSabio tool-loop turns). Per-session wiring would
        # require constructing a fresh engine per request, which is out of
        # scope for this change.
        gran_sabio = GranSabioEngine(ai_service=ai_service, tool_event_callback=None)

# Active sessions storage
active_sessions: Dict[str, Dict] = {}
# Initialized during FastAPI startup to bind the lock to the running event loop
active_sessions_lock: Optional[asyncio.Lock] = None
_session_cleanup_task: Optional[asyncio.Task] = None
_session_cleanup_wake_event: Optional[asyncio.Event] = None
_session_cleanup_activity_counter = 0
_project_hard_stop_completion_tasks: Set[asyncio.Task] = set()
_project_session_end_tasks: Set[asyncio.Task] = set()
_debug_status_update_tasks: Set[asyncio.Task] = set()
# Coalesced project-status publisher state (audit GEN-04): at most one
# publisher task per project; the latest pending snapshot always wins.
_project_status_event_tasks: Dict[str, asyncio.Task] = {}
_project_status_event_pending: Dict[str, Tuple[str, str, Optional[int]]] = {}
_project_status_event_task_set: Set[asyncio.Task] = set()
_BACKGROUND_DRAIN_TIMEOUT_SECONDS = 2.0
_DEBUG_STATUS_UPDATE_TIMEOUT_SECONDS = 2.0

# Zombie sweep tuning (audit GEN-02): a non-terminal session only becomes a
# zombie when its inactivity dwarfs the worst-case silent window of a single
# provider call, so legitimately long generations are never touched.
_ZOMBIE_SESSION_AGE_MULTIPLIER = 24
_ZOMBIE_SESSION_CALL_TIMEOUT_MULTIPLIER = 4


def _track_background_task(task: asyncio.Task, task_set: Set[asyncio.Task]) -> None:
    task_set.add(task)
    task.add_done_callback(task_set.discard)


def _log_background_task_result(task: asyncio.Task) -> None:
    task_name = task.get_name() if hasattr(task, "get_name") else "background-task"
    try:
        task.result()
    except asyncio.CancelledError:
        logger.debug("Background task was cancelled: %s", task_name)
    except Exception:
        logger.exception("Background task failed: %s", task_name)


async def _drain_background_tasks(
    task_set: Set[asyncio.Task],
    *,
    label: str,
    timeout: float = _BACKGROUND_DRAIN_TIMEOUT_SECONDS,
) -> None:
    """Give tracked background writes a bounded chance to finish."""
    pending = [task for task in list(task_set) if not task.done()]
    if not pending:
        return
    done, still_pending = await asyncio.wait(pending, timeout=timeout)
    for task in done:
        _log_background_task_result(task)
    for task in still_pending:
        task.cancel()
    if still_pending:
        await asyncio.gather(*still_pending, return_exceptions=True)
        logger.warning(
            "Cancelled %d pending %s task(s) during shutdown after %.1fs",
            len(still_pending),
            label,
            timeout,
        )


def _signal_session_cleanup_activity() -> None:
    """Wake the cleanup loop when new session work arrives during idle cadence."""
    global _session_cleanup_activity_counter
    _session_cleanup_activity_counter += 1
    wake_event = _session_cleanup_wake_event
    if wake_event is not None:
        wake_event.set()


async def _wait_for_session_cleanup_interval(seconds: int, *, wakeable: bool) -> bool:
    """Sleep for cleanup cadence, optionally waking early on new session activity."""
    if not wakeable:
        await asyncio.sleep(seconds)
        return False

    wake_event = _session_cleanup_wake_event
    if wake_event is None:
        await asyncio.sleep(seconds)
        return False

    counter_before_clear = _session_cleanup_activity_counter
    wake_event.clear()
    if _session_cleanup_activity_counter != counter_before_clear:
        return True

    try:
        await asyncio.wait_for(wake_event.wait(), timeout=seconds)
        return True
    except asyncio.TimeoutError:
        return False


def _track_project_hard_stop_task(task: asyncio.Task) -> None:
    _track_background_task(task, _project_hard_stop_completion_tasks)


def _log_project_hard_stop_task_result(task: asyncio.Task) -> None:
    task_name = task.get_name() if hasattr(task, "get_name") else "project-hard-stop"
    try:
        task.result()
    except asyncio.CancelledError:
        logger.warning("Detached project hard-stop task was cancelled: %s", task_name)
    except Exception:
        logger.exception("Detached project hard-stop task failed: %s", task_name)

# Track project identifiers allocated ahead of generation requests
reserved_project_ids: Set[str] = set()
_reserved_project_id_timestamps: Dict[str, float] = {}

# Project-phase streaming subscribers.
# For each project and phase we keep a list of asyncio.Queue subscribers.
# We intentionally do NOT buffer historical chunks; queues only carry live events.
project_phase_streams: Dict[str, Dict[str, List[asyncio.Queue[str]]]] = {}
project_phase_streams_lock: Optional[asyncio.Lock] = None

# Project status streaming subscribers (project-level snapshots on status changes)
project_status_streams: Dict[str, List[asyncio.Queue[str]]] = {}
project_status_streams_lock: Optional[asyncio.Lock] = None



def _serialize_for_debug(value: Any) -> Any:
    """Convert complex objects into JSON-serializable structures for debugger."""
    if value is None:
        return None

    if isinstance(value, BaseModel):
        try:
            return value.model_dump(mode="json", exclude_unset=False)  # type: ignore[attr-defined]
        except Exception:
            return value.dict()  # type: ignore[attr-defined]

    if isinstance(value, datetime):
        return value.isoformat()

    if isinstance(value, dict):
        return {key: _serialize_for_debug(val) for key, val in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [_serialize_for_debug(item) for item in value]

    summary_callable = getattr(value, "summary", None)
    if callable(summary_callable):
        try:
            return summary_callable()
        except Exception:
            pass

    if hasattr(value, "__dict__") and not isinstance(value, str):
        return {
            key: _serialize_for_debug(val)
            for key, val in value.__dict__.items()
            if not key.startswith("_")
        }

    return value


def _parse_debug_json(value: Optional[str]) -> Any:
    """Best-effort JSON parsing for debugger API responses."""
    if not value:
        return None
    try:
        return json.loads(value)
    except Exception:
        return value


async def _debug_session_start(
    session_id: str,
    *,
    request_payload: Any,
    preflight_payload: Any,
    project_id: Optional[str] = None,
    attachments: Optional[List[ResolvedAttachment]] = None,
    preflight_context: Optional[List[str]] = None,
) -> None:
    """Persist session initialization metadata."""
    if not debug_logger:
        return
    try:
        # Both records describe the same initialization snapshot, even if the
        # caller's model changes while the first persistence operation awaits.
        serialized_request = _serialize_for_debug(request_payload)
        serialized_preflight = _serialize_for_debug(preflight_payload)
        await debug_logger.record_session_start(
            session_id,
            request_payload=serialized_request,
            preflight_payload=serialized_preflight,
            status="initializing",
            project_id=project_id,
        )
        details = {
            "request": serialized_request,
            "preflight": serialized_preflight,
            "project_id": project_id,
            "attachments": [_serialize_for_debug(item) for item in (attachments or [])],
            "preflight_context": preflight_context or [],
        }
        await debug_logger.record_event(
            session_id,
            event_type="session_initialized",
            payload={
                "timestamp": datetime.utcnow().isoformat(),
                "details": details,
            },
        )
    except DebuggerPersistenceError:
        raise
    except Exception:
        logger.exception("Failed to record debugger session start for %s", session_id)


async def _debug_record_event(session_id: str, event_type: str, payload: Any) -> None:
    """Safely store chronological events for a session."""
    if not debug_logger:
        return
    try:
        await debug_logger.record_event(
            session_id,
            event_type=event_type,
            payload={
                "timestamp": datetime.utcnow().isoformat(),
                "data": _serialize_for_debug(payload),
            },
        )
    except DebuggerPersistenceError:
        raise
    except Exception:
        logger.exception("Failed to record debugger event %s for %s", event_type, session_id)


async def _debug_update_status(
    session_id: str,
    *,
    status: Optional[str] = None,
    final_payload: Any = None,
    phase: Optional[str] = None,
) -> None:
    """Update debugger session status and current phase."""
    if not debug_logger:
        return
    try:
        await debug_logger.update_session_status(
            session_id,
            status=status,
            final_payload=_serialize_for_debug(final_payload) if final_payload is not None else None,
            phase=phase,
        )
        if status == GenerationStatus.CANCELLED.value and isinstance(final_payload, dict):
            if final_payload.get("costs") is not None:
                await _debug_record_usage(session_id, final_payload["costs"])
    except DebuggerPersistenceError:
        raise
    except Exception:
        logger.exception("Failed to update debugger status for %s", session_id)


async def _debug_record_usage(session_id: str, usage_payload: Any) -> None:
    """Store usage/cost metadata."""
    if not debug_logger:
        return
    try:
        await debug_logger.record_usage_summary(session_id, _serialize_for_debug(usage_payload))
    except DebuggerPersistenceError:
        raise
    except Exception:
        logger.exception("Failed to record debugger usage summary for %s", session_id)


def _status_to_debug_value(status: Any) -> Optional[str]:
    """Convert status enum/string values to debugger status text."""
    if status is None:
        return None
    return status.value if isinstance(status, GenerationStatus) else str(status)


async def _debug_update_status_with_timeout(
    session_id: str,
    *,
    status: Optional[str] = None,
    final_payload: Any = None,
    phase: Optional[str] = None,
    timeout: float = _DEBUG_STATUS_UPDATE_TIMEOUT_SECONDS,
) -> None:
    """Run a debugger status update with a small upper bound."""
    try:
        await asyncio.wait_for(
            _debug_update_status(
                session_id,
                status=status,
                final_payload=final_payload,
                phase=phase,
            ),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        logger.warning(
            "Timed out updating debugger status for %s after %.1fs",
            session_id,
            timeout,
        )


async def _debug_record_session_transition(
    session_id: str,
    *,
    status: Optional[str] = None,
    phase: Optional[str] = None,
) -> None:
    """Persist relevant non-terminal lifecycle transitions in the debugger DB.

    The phase is denormalized onto the session row (C13.5) so ``GET
    /debugger/sessions`` can show what each run was doing without replaying its
    event timeline. A pure phase change carries no status and must still be
    written.
    """
    if status is not None or phase is not None:
        await _debug_update_status_with_timeout(
            session_id,
            status=status,
            phase=phase,
        )
    await _debug_record_event(
        session_id,
        "session_transition",
        {
            "status": status,
            "phase": phase,
        },
    )


async def _debug_record_session_cancelled(
    session_id: str,
    *,
    reason: str,
    cancel_mode: str,
    final_result: Dict[str, Any],
) -> None:
    """Persist terminal cancellation details in the debugger DB."""
    await _debug_record_event(
        session_id,
        "session_cancelled",
        {
            "reason": reason,
            "cancel_mode": cancel_mode,
            "final_result": final_result,
        },
    )
    await _debug_update_status_with_timeout(
        session_id,
        status=GenerationStatus.CANCELLED.value,
        final_payload=final_result,
    )


def queue_debug_session_transition(
    session_id: str,
    *,
    status: Optional[str] = None,
    phase: Optional[str] = None,
) -> None:
    """Schedule debugger lifecycle persistence for synchronous session mutators."""
    if not debug_logger or (status is None and phase is None):
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        logger.debug("Unable to schedule debugger session transition (no running loop)")
        return
    task = loop.create_task(
        _debug_record_session_transition(session_id, status=status, phase=phase),
        name=f"debug-session-transition:{session_id}",
    )
    _track_background_task(task, _debug_status_update_tasks)
    task.add_done_callback(_log_background_task_result)

@app.on_event("startup")
async def startup_event():
    """Initialize services and background tasks on startup"""
    global active_sessions_lock, project_phase_streams_lock, project_status_streams_lock, debug_logger
    global _session_cleanup_task, _session_cleanup_wake_event
    active_sessions_lock = asyncio.Lock()
    project_phase_streams_lock = asyncio.Lock()
    project_status_streams_lock = asyncio.Lock()
    _session_cleanup_wake_event = asyncio.Event()

    # Upgrade old three-field subscription catalogs before admitting clients.
    # A failed refresh preserves the account and the previous dated metadata.
    from personal_subscription import refresh_personal_catalog

    try:
        if await refresh_personal_catalog(config):
            logger.info("Selected ChatGPT subscription catalog refreshed")
    except Exception as exc:
        logger.warning("ChatGPT catalog refresh unavailable (%s); saved account and catalog preserved",
                       type(exc).__name__)

    # Initialize services early to catch any configuration issues
    try:
        _ensure_services()
        logger.info("AI services initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize AI services: {e}")
        # Don't fail startup, services will be initialized on first use

    # Initialize debugger persistence
    try:
        debug_logger = await get_debug_logger(
            enabled=config.DEBUGGER.enabled,
            db_path=config.DEBUGGER.db_path,
            retention_days=config.DEBUGGER.retention_days,
            backend=config.DEBUGGER.backend,
            database_url=config.DEBUGGER.database_url.get_secret_value(),
            instance_id=config.DEBUGGER.instance_id,
            persistence_policy=config.DEBUGGER.persistence_policy(),
        )
        # Retention is owned entirely by the debugger (C13.1): with
        # DEBUGGER_RETENTION_DAYS unset or 0 nothing is ever deleted, and
        # initialize() only runs cleanup when a window is configured. There is
        # deliberately no startup cleanup call here.
        await debug_logger.initialize()
        if config.DEBUGGER.enabled and debug_logger.storage_available:
            logger.info(
                "Debugger persistence initialized (retention: %s)",
                f"{debug_logger.retention_days} days"
                if debug_logger.retention_days is not None
                else "unlimited",
            )
        elif config.DEBUGGER.enabled and debug_logger.storage_disabled_reason:
            logger.warning(
                "Debugger persistence disabled during startup: %s",
                debug_logger.storage_disabled_reason,
            )
    except Exception as e:
        logger.error(f"Failed to initialize debugger persistence: {e}")
        debug_logger = None

    # Initialize session cleanup
    await perform_session_cleanup()
    _session_cleanup_task = asyncio.create_task(session_cleanup_loop(), name="session-cleanup")

    # Disabled deployments must not instantiate or open feedback storage.
    if config.FEEDBACK_MEMORY.enabled:
        try:
            await initialize_feedback_system()
            logger.info("Feedback memory system initialized successfully")
            # Run cleanup for feedback memory on startup
            feedback_mgr = get_feedback_manager()
            await feedback_mgr.cleanup_old_data()
        except Exception as e:
            logger.error(f"Failed to initialize feedback memory system: {e}")
            # Don't fail startup, system can work without feedback memory

@app.on_event("shutdown")
async def shutdown_event():
    """Clean up resources on shutdown"""
    global _session_cleanup_task
    logger.info("Shutting down Gran Sabio LLM Engine...")

    from counting_executor import shutdown_counting_executor

    await shutdown_counting_executor()

    cleanup_task = _session_cleanup_task
    if cleanup_task is not None:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass
        _session_cleanup_task = None

    # Close the shared AI service instance connections
    try:
        # Get the shared AI service instance
        shared_ai_service = get_ai_service()
        if shared_ai_service and hasattr(shared_ai_service, 'close'):
            if asyncio.iscoroutinefunction(shared_ai_service.close):
                await shared_ai_service.close()
                logger.info("AI service connections closed successfully")
            else:
                shared_ai_service.close()
                logger.info("AI service connections closed successfully")
    except Exception as e:
        logger.error(f"Error closing AI service: {e}")

    # Preserve resource reservations while closing the coordinator.
    from local_resources import close_local_resource_manager

    await close_local_resource_manager()

    from personal_subscription import close_personal_subscription

    close_personal_subscription()

    # Shutdown feedback memory system
    try:
        await shutdown_feedback_system()
        logger.info("Feedback memory system closed successfully")
    except Exception as e:
        logger.error(f"Error closing feedback memory system: {e}")

    try:
        await _drain_background_tasks(
            _project_session_end_tasks,
            label="project session-end",
        )
        await _drain_background_tasks(
            _project_status_event_task_set,
            label="project status event",
        )
        await _drain_background_tasks(
            _debug_status_update_tasks,
            label="debug status update",
        )
    except Exception as e:
        logger.error(f"Error draining lifecycle background tasks: {e}")

    # Shutdown debugger persistence
    try:
        await shutdown_debug_logger()
        logger.info("Debugger persistence closed successfully")
    except Exception as e:
        logger.error(f"Error shutting down debugger persistence: {e}")

    logger.info("Shutdown complete")
    await close_runtime_logging()


async def register_session(session_id: str, session_data: Dict[str, Any]) -> None:
    """Store or replace a session under the shared lock."""
    guard = await cancellation_registry.get_session_commit_guard(session_id)
    session_data["_hard_cancel_event"] = guard.dispatch_sealed_event

    def _store() -> bool:
        existing = active_sessions.get(session_id)
        if existing is not None and is_terminal_session(existing) and not is_terminal_session(session_data):
            existing["late_writes_blocked"] = existing.get("late_writes_blocked", 0) + 1
            logger.debug(
                "Blocked non-terminal session overwrite after terminal status for session %s",
                session_id,
            )
            return False
        active_sessions[session_id] = session_data
        return True

    lock = active_sessions_lock
    if lock is None:
        stored = _store()
    else:
        async with lock:
            stored = _store()
    if stored:
        _signal_session_cleanup_activity()


async def mutate_session(session_id: str, mutator: Callable[[Dict[str, Any]], T]) -> Optional[T]:
    """Run a mutator while holding the session lock."""
    return await session_store.mutate_session(
        active_sessions,
        active_sessions_lock,
        session_id,
        mutator,
    )


async def mutate_session_if_not_hard_cancelled(
    session_id: str,
    mutator: Callable[[Dict[str, Any]], T],
) -> Optional[T]:
    """Run a synchronous session mutation unless the registry hard-stop seal is set."""
    guard = await cancellation_registry.get_session_commit_guard(session_id)
    if guard.hard_cancelled():
        await increment_late_writes_blocked(session_id)
        return None

    def _guarded(session: Dict[str, Any]) -> Optional[T]:
        if guard.hard_cancelled() or session.get("hard_cancelled"):
            session["late_writes_blocked"] = session.get("late_writes_blocked", 0) + 1
            return None
        return mutator(session)

    return await mutate_session(session_id, _guarded)


async def increment_late_writes_blocked(session_id: str) -> None:
    """Increment the hard-cancel late-write counter without running arbitrary mutations."""
    await session_store.increment_late_writes_blocked(
        active_sessions,
        active_sessions_lock,
        session_id,
    )


async def pop_session(session_id: str) -> Optional[Dict[str, Any]]:
    """Remove a session safely and return it if present."""
    lock = active_sessions_lock
    if lock is None:
        session = active_sessions.pop(session_id, None)
    else:
        async with lock:
            session = active_sessions.pop(session_id, None)
    if session is not None:
        await cancellation_registry.unregister_session(session_id)
    return session


async def session_exists(session_id: str) -> bool:
    """Check if a session exists under lock."""
    return await session_store.session_exists(
        active_sessions,
        active_sessions_lock,
        session_id,
    )


async def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a session safely under lock."""
    return await session_store.get_session(
        active_sessions,
        active_sessions_lock,
        session_id,
    )


def _is_hard_cancel_sealed(session: Dict[str, Any]) -> bool:
    """Return True when the session is hard-cancelled locally or via registry seal."""
    event = session.get("_hard_cancel_event")
    event_sealed = bool(event is not None and hasattr(event, "is_set") and event.is_set())
    return bool(session.get("hard_cancelled") or event_sealed)


def _store_final_result(
    session: Dict[str, Any],
    final_result: Dict[str, Any],
    session_id: Optional[str] = None,
    final_status: Optional[str] = None,
    *,
    queue_session_end: bool = True,
) -> None:
    """Persist the final_result for a session while attaching project metadata."""
    status_obj = final_status if final_status is not None else final_result.get("status", "")
    final_status_value = status_obj.value if isinstance(status_obj, GenerationStatus) else str(status_obj)
    current_status = session.get("status")
    current_status_value = (
        current_status.value if isinstance(current_status, GenerationStatus) else str(current_status)
    )
    terminal_status_values = {
        GenerationStatus.COMPLETED.value,
        GenerationStatus.REJECTED.value,
        GenerationStatus.FAILED.value,
        GenerationStatus.CANCELLED.value,
    }
    if (
        session.get("final_result") is not None
        and current_status_value in terminal_status_values
        and final_status_value != current_status_value
        and str(final_result.get("status", "")) != current_status_value
    ):
        session["late_writes_blocked"] = session.get("late_writes_blocked", 0) + 1
        logger.debug(
            "Blocked final_result overwrite after terminal status for session %s: %s -> %s",
            session_id or session.get("session_id"),
            current_status_value,
            final_status_value,
        )
        return
    if (
        _is_hard_cancel_sealed(session)
        and final_status_value != GenerationStatus.CANCELLED.value
        and final_result.get("status") != GenerationStatus.CANCELLED.value
    ):
        session["late_writes_blocked"] = session.get("late_writes_blocked", 0) + 1
        logger.debug("Blocked final_result overwrite after hard stop for session %s", session_id or session.get("session_id"))
        return
    last_generation_error = session.get("last_generation_error")
    finish_metadata = session.get("generation_finish_metadata")
    existing_error_code = (
        final_result.get("error_code") or session.get("error_code")
    )
    has_conflicting_terminal_error = bool(
        existing_error_code and existing_error_code != "output_token_limit"
    )
    if (
        final_status_value
        in {
            GenerationStatus.REJECTED.value,
            GenerationStatus.FAILED.value,
        }
        and not session.get("iterations")
        and not has_conflicting_terminal_error
        and isinstance(last_generation_error, dict)
        and last_generation_error.get("reason") == "output_token_limit"
    ):
        finish_reason = None
        if isinstance(finish_metadata, dict):
            finish_reason = finish_metadata.get(
                "finish_reason"
            ) or finish_metadata.get("provider_stop_reason")

        if not final_result.get("error_type"):
            final_result["error_type"] = "generation_error"
        if not final_result.get("error_code"):
            final_result["error_code"] = "output_token_limit"
        if final_result.get("output_truncated") is not True:
            final_result["output_truncated"] = True
        if finish_reason and not final_result.get("finish_reason"):
            final_result["finish_reason"] = finish_reason

        if not session.get("error_type"):
            session["error_type"] = final_result["error_type"]
        if not session.get("error_code"):
            session["error_code"] = final_result["error_code"]
        if session.get("output_truncated") is not True:
            session["output_truncated"] = True
        if finish_reason and not session.get("finish_reason"):
            session["finish_reason"] = finish_reason
    project_id = session.get("project_id")
    if project_id:
        final_result.setdefault("project_id", project_id)
    session["final_result"] = final_result
    status = final_result.get("status") or final_status or session.get("status")
    session_identifier = session_id or session.get("session_id")  # session_id not stored; caller should pass when available
    if queue_session_end and status and session_identifier:
        queue_project_session_end(session, session_identifier, str(status))


def _reserve_project_id(project_id: str) -> None:
    """Track project identifiers that clients intend to reuse."""
    if project_id:
        reserved_project_ids.add(project_id)
        _reserved_project_id_timestamps[project_id] = time.monotonic()


def _is_project_reserved(project_id: str) -> bool:
    """Check if a project identifier has already been reserved."""
    if not project_id:
        return False
    if project_id in reserved_project_ids:
        return True
    # Fallback check across active sessions to treat in-flight IDs as reserved
    # Use defensive copy to avoid RuntimeError if dict changes during iteration
    return any(session.get("project_id") == project_id for session in list(active_sessions.values()))


async def start_project_runtime(project_id: str) -> Dict[str, Any]:
    """Activate a project runtime for new work."""
    if not project_id:
        return {"project_id": project_id, "was_cancelled": False, "project_epoch": 0}
    _reserve_project_id(project_id)
    result = await cancellation_registry.clear_project_cancellation(project_id)
    await publish_project_status_event(project_id, "project", "project_started")
    return result


def _build_cancelled_final_result(
    session: Dict[str, Any],
    *,
    reason: str,
) -> Dict[str, Any]:
    # Only accepted content may reach a canonical payload: ``generation_content``
    # now carries the live draft of the attempt in progress (C2), so a
    # cancellation must never promote it to the result.
    raw_content = session.get("last_generated_content") or ""
    if not raw_content:
        raw_content = "No content generated before cancellation"
    original_request = session.get("request")
    return {
        "content": raw_content,
        "final_iteration": session.get("current_iteration", 0),
        "final_score": 0.0,
        "approved": False,
        "failure_reason": reason,
        "generated_at": datetime.now().isoformat(),
        "project_id": session.get("project_id"),
        "status": GenerationStatus.CANCELLED.value,
        "cancel_mode": session.get("cancel_mode"),
        "request_name": session.get("request_name"),
        "content_type": getattr(original_request, "content_type", None) if original_request else None,
    }


def is_terminal_session(session: Dict[str, Any]) -> bool:
    """Return True when a session has already reached a final status."""
    return session_store.is_terminal_session(
        session,
        {
            GenerationStatus.COMPLETED.value,
            GenerationStatus.REJECTED.value,
            GenerationStatus.FAILED.value,
            GenerationStatus.CANCELLED.value,
        },
    )


def apply_session_cancelled_state(
    session: Dict[str, Any],
    session_id: str,
    *,
    cancel_mode: str,
    reason: str,
    hard: bool,
    queue_events: bool = True,
) -> Dict[str, Any]:
    """Force a session into cancelled state and persist a partial final result."""
    session["cancelled"] = True
    session["cancel_mode"] = cancel_mode
    session["cancel_requested_at"] = datetime.now().isoformat()
    if hard:
        session["hard_cancelled"] = True
        session["hard_cancel_reason"] = reason
    final_result = _build_cancelled_final_result(session, reason=reason)
    final_result["session_id"] = session_id
    final_result["cancel_mode"] = cancel_mode
    if session.get("request"):
        attach_usage_metadata(session, final_result, session["request"])
    _store_final_result(
        session,
        final_result,
        session_id,
        final_status=GenerationStatus.CANCELLED.value,
        queue_session_end=queue_events,
    )
    session["status"] = GenerationStatus.CANCELLED
    session["completed_at"] = datetime.now()
    session["current_phase"] = SessionPhase.CANCELLED
    if queue_events:
        queue_project_status_event(session, session_id, "status_change")
    return final_result


async def pause_project_runtime(project_id: str) -> Dict[str, Any]:
    """Cooperatively pause all current sessions in a project and block new admissions."""
    snapshot = await cancellation_registry.request_project_soft_cancel(project_id)
    session_ids = set(snapshot.get("session_ids") or set())
    cancelled_count = 0
    cancelled_debug_updates: List[Tuple[str, Dict[str, Any], str, str]] = []

    def _pause_sessions() -> None:
        nonlocal cancelled_count
        for session_id, session in active_sessions.items():
            if session.get("project_id") != project_id:
                continue
            if session_ids and session_id not in session_ids:
                continue
            if not is_terminal_session(session):
                final_result = apply_session_cancelled_state(
                    session,
                    session_id,
                    cancel_mode=CancelMode.SOFT.value,
                    reason="Project paused by user",
                    hard=False,
                )
                cancelled_debug_updates.append(
                    (
                        session_id,
                        final_result,
                        CancelMode.SOFT.value,
                        "Project paused by user",
                    )
                )
                cancelled_count += 1

    lock = active_sessions_lock
    if lock is None:
        _pause_sessions()
    else:
        async with lock:
            _pause_sessions()

    for session_id, final_result, cancel_mode, reason in cancelled_debug_updates:
        await _debug_record_session_cancelled(
            session_id,
            reason=reason,
            cancel_mode=cancel_mode,
            final_result=final_result,
        )

    await publish_project_status_event(project_id, "project", "project_paused")
    return {
        "project_id": project_id,
        "status": "paused",
        "sessions_cancelled": cancelled_count,
        "mode": CancelMode.SOFT.value,
        "provider_calls_closed": snapshot.get("provider_calls_closed", 0),
    }


async def _hard_stop_project_runtime_impl(project_id: str) -> Dict[str, Any]:
    """Hard-stop all current sessions in a project."""
    snapshot = await cancellation_registry.seal_project_for_hard_cancel(project_id)
    hard_stop_id = snapshot.get("hard_stop_id")
    snapshot_epoch = snapshot.get("project_epoch")
    registry_session_ids = set(snapshot.get("session_ids") or set())

    async def _complete_hard_stop() -> Dict[str, Any]:
        total_tasks_cancelled = 0
        total_provider_calls_closed = 0
        cancelled_count = 0
        cancel_result = {"tasks_cancelled": 0, "provider_calls_closed": 0}
        session_ids: Set[str] = set(registry_session_ids)
        pending_session_ids: Set[str] = set(registry_session_ids)
        cancelled_session_end_events: List[Tuple[str, str, str, Optional[str], Optional[int]]] = []
        cancelled_debug_updates: List[Tuple[str, Dict[str, Any], str, str]] = []
        status_stream_closed = False

        async def _request_cancel_for_sessions(cancel_session_ids: Set[str]) -> None:
            nonlocal total_tasks_cancelled, total_provider_calls_closed
            if not cancel_session_ids:
                return
            ordered_session_ids = sorted(cancel_session_ids)
            retry_results = await asyncio.gather(
                *(
                    cancellation_registry.request_hard_cancel(session_id)
                    for session_id in ordered_session_ids
                ),
                return_exceptions=True,
            )
            for session_id, retry_result in zip(ordered_session_ids, retry_results):
                if isinstance(retry_result, BaseException):
                    logger.debug("Project hard-stop cleanup failed for session %s: %s", session_id, retry_result)
                    continue
                total_tasks_cancelled += int(retry_result.get("tasks_cancelled", 0))
                total_provider_calls_closed += int(retry_result.get("provider_calls_closed", 0))
                pending_session_ids.discard(session_id)

        async def _finalize_hard_stop() -> None:
            nonlocal status_stream_closed
            try:
                await _request_cancel_for_sessions(set(pending_session_ids))
                if not status_stream_closed:
                    try:
                        await publish_project_status_event(
                            project_id,
                            "project",
                            "project_cancelled",
                            expected_project_epoch=snapshot_epoch,
                        )
                        await close_project_status_stream(
                            project_id,
                            "project_cancelled",
                            expected_project_epoch=snapshot_epoch,
                        )
                        status_stream_closed = True
                    except Exception:
                        logger.debug("Unable to close project status stream during hard stop", exc_info=True)
            finally:
                await cancellation_registry.finish_project_hard_cancel(
                    project_id,
                    hard_stop_id=hard_stop_id,
                )

        async def _run_finalizer() -> None:
            finalizer_task = asyncio.create_task(
                _finalize_hard_stop(),
                name=f"project-hard-stop-finalize:{project_id}:{hard_stop_id or 'unknown'}",
            )
            _track_project_hard_stop_task(finalizer_task)
            try:
                await asyncio.shield(finalizer_task)
            except asyncio.CancelledError:
                finalizer_task.add_done_callback(_log_project_hard_stop_task_result)
                raise

        try:
            await _request_cancel_for_sessions(registry_session_ids)

            def _active_project_session_ids() -> Set[str]:
                return {
                    session_id
                    for session_id, session in active_sessions.items()
                    if session.get("project_id") == project_id
                    and not is_terminal_session(session)
                    and session.get("project_epoch") == snapshot_epoch
                }

            lock = active_sessions_lock
            if lock is None:
                active_project_session_ids = _active_project_session_ids()
            else:
                async with lock:
                    active_project_session_ids = _active_project_session_ids()

            session_ids = registry_session_ids | active_project_session_ids
            pending_session_ids.update(session_ids - registry_session_ids)
            await _request_cancel_for_sessions(session_ids - registry_session_ids)

            cancel_result = {
                "tasks_cancelled": total_tasks_cancelled,
                "provider_calls_closed": total_provider_calls_closed,
            }

            late_session_ids: Set[str] = set()

            def _cancel_sessions() -> None:
                nonlocal cancelled_count
                for session_id, session in active_sessions.items():
                    if session.get("project_id") != project_id:
                        continue
                    if session.get("project_epoch") != snapshot_epoch:
                        continue
                    if not is_terminal_session(session):
                        if session_id not in session_ids:
                            session_ids.add(session_id)
                            pending_session_ids.add(session_id)
                            late_session_ids.add(session_id)
                        final_result = apply_session_cancelled_state(
                            session,
                            session_id,
                            cancel_mode=CancelMode.HARD.value,
                            reason="Project hard-stopped by user",
                            hard=True,
                            queue_events=False,
                        )
                        session["tasks_cancelled"] = cancel_result.get("tasks_cancelled", 0)
                        session["provider_calls_closed"] = cancel_result.get("provider_calls_closed", 0)
                        cancelled_session_end_events.append(
                            (
                                project_id,
                                session_id,
                                GenerationStatus.CANCELLED.value,
                                session.get("request_name"),
                                session.get("project_epoch"),
                            )
                        )
                        cancelled_debug_updates.append(
                            (
                                session_id,
                                final_result,
                                CancelMode.HARD.value,
                                "Project hard-stopped by user",
                            )
                        )
                        cancelled_count += 1

            if lock is None:
                _cancel_sessions()
            else:
                async with lock:
                    _cancel_sessions()

            await _request_cancel_for_sessions(late_session_ids)

            for (
                event_project_id,
                event_session_id,
                event_status,
                event_request_name,
                event_project_epoch,
            ) in cancelled_session_end_events:
                await publish_project_session_end(
                    event_project_id,
                    event_session_id,
                    event_status,
                    event_request_name,
                    event_project_epoch,
                )

            for event_session_id, final_result, cancel_mode, reason in cancelled_debug_updates:
                await _debug_record_session_cancelled(
                    event_session_id,
                    reason=reason,
                    cancel_mode=cancel_mode,
                    final_result=final_result,
                )

            phases = ["auto_qa", "preflight", "generation", "qa", "arbiter", "smart_edit", "consensus", "gran_sabio"]
            for phase in phases:
                await publish_project_phase_chunk(
                    project_id,
                    phase,
                    content=None,
                    project_epoch=snapshot.get("project_epoch"),
                    event="project_end",
                    status="cancelled",
                    end_stream=True,
                )
            await publish_project_status_event(
                project_id,
                "project",
                "project_cancelled",
                expected_project_epoch=snapshot.get("project_epoch"),
            )
            await close_project_status_stream(
                project_id,
                "project_cancelled",
                expected_project_epoch=snapshot.get("project_epoch"),
            )
            status_stream_closed = True
        finally:
            await _run_finalizer()

        return {
            "project_id": project_id,
            "status": "cancelled",
            "mode": CancelMode.HARD.value,
            "sessions_cancelled": cancelled_count,
            "tasks_cancelled": cancel_result.get("tasks_cancelled", 0),
            "provider_calls_closed": cancel_result.get("provider_calls_closed", 0),
        }

    return await _complete_hard_stop()


async def hard_stop_project_runtime(project_id: str) -> Dict[str, Any]:
    """Hard-stop all current sessions in a project."""
    completion_task = asyncio.create_task(
        _hard_stop_project_runtime_impl(project_id),
        name=f"project-hard-stop:{project_id}",
    )
    _track_project_hard_stop_task(completion_task)
    try:
        return await asyncio.shield(completion_task)
    except asyncio.CancelledError:
        completion_task.add_done_callback(_log_project_hard_stop_task_result)
        raise


async def is_project_cancelled_or_stopping(project_id: str) -> bool:
    """Return whether project admission should be rejected."""
    if not project_id:
        return False
    return await cancellation_registry.is_project_cancelled_or_stopping(project_id)


# --- Project-phase streaming utilities ---

async def subscribe_project_phase(project_id: str, phase: str) -> asyncio.Queue[str]:
    """
    Register a subscriber queue for a project/phase stream.

    The queue carries live chunks only (no history). Caller is responsible for
    calling unsubscribe_project_phase when finished.
    """
    queue: asyncio.Queue[str] = asyncio.Queue(maxsize=1000)
    if not project_id:
        return queue

    lock = project_phase_streams_lock
    if lock is None:
        phase_map = project_phase_streams.setdefault(project_id, {})
        phase_map.setdefault(phase, []).append(queue)
        return queue

    async with lock:
        phase_map = project_phase_streams.setdefault(project_id, {})
        phase_map.setdefault(phase, []).append(queue)
    return queue


async def unsubscribe_project_phase(project_id: str, phase: str, queue: asyncio.Queue[str]) -> None:
    """Remove a subscriber queue from a project/phase stream."""
    if not project_id:
        return

    lock = project_phase_streams_lock
    if lock is None:
        phase_map = project_phase_streams.get(project_id)
        if not phase_map:
            return
        subscribers = phase_map.get(phase, [])
        if queue in subscribers:
            subscribers.remove(queue)
        if not subscribers:
            phase_map.pop(phase, None)
        if not phase_map:
            project_phase_streams.pop(project_id, None)
        return

    async with lock:
        phase_map = project_phase_streams.get(project_id)
        if not phase_map:
            return
        subscribers = phase_map.get(phase, [])
        if queue in subscribers:
            subscribers.remove(queue)
        if not subscribers:
            phase_map.pop(phase, None)
        if not phase_map:
            project_phase_streams.pop(project_id, None)


# Maximum byte size for the ``data`` field carried by project/phase events.
# Events exceeding this size are degraded to a preview to avoid blowing up
# SSE subscribers or the queue. Keep in sync with the docstring of
# ``publish_project_phase_chunk``.
_PROJECT_PHASE_DATA_MAX_BYTES = 8192
_MONITOR_CONTENT_SNAPSHOT_MAX_CHARS = 50000

# Monotonic content-event sequence per (session_id, phase). Subscribers use it
# to DETECT loss: the project bus is best-effort fan-out and drops events when
# a subscriber queue is full, so a gap in this sequence is the only honest
# signal that something was missed. Numbers are only spent when at least one
# subscriber is attached to the phase; counters are released with the session
# in ``cleanup_session_sidecars``.
_session_phase_sequences: Dict[str, Dict[str, int]] = {}


def _next_content_sequence(session_id: str, phase: str) -> int:
    """Return the next monotonic sequence number for a session/phase stream."""
    phase_counters = _session_phase_sequences.setdefault(session_id, {})
    sequence = phase_counters.get(phase, 0) + 1
    phase_counters[phase] = sequence
    return sequence


def reset_session_event_sequences(session_id: str) -> None:
    """Release the sequence counters of a session leaving the runtime."""
    _session_phase_sequences.pop(session_id, None)


def _build_monitor_text_snapshot(value: Any) -> Optional[Dict[str, Any]]:
    """Return a bounded text snapshot for late `/monitor` connections."""
    if not isinstance(value, str) or not value:
        return None
    omitted = max(0, len(value) - _MONITOR_CONTENT_SNAPSHOT_MAX_CHARS)
    text = value[-_MONITOR_CONTENT_SNAPSHOT_MAX_CHARS:] if omitted else value
    return {
        "text": text,
        "truncated": bool(omitted),
        "omitted_chars": omitted,
    }


def _session_stopped_by_content_filter(session: Dict[str, Any]) -> bool:
    """Return whether this session ended on a provider content-filter stop."""
    category = session.get("finish_reason_category")
    if not isinstance(category, str):
        return False
    return category.strip().casefold() == "content_filter"


def _build_monitor_content_snapshot(
    session: Dict[str, Any],
    *,
    visibility: str = Visibility.FULL,
) -> Dict[str, Dict[str, Any]]:
    """Collect bounded per-phase text already accumulated in the session.

    Every entry carries the ``content_status`` of the text it exposes (C0.1), so
    a late-joining subscriber reads the snapshot with the same honest labels the
    live stream carries instead of guessing. After a provider content-filter
    stop the live draft surfaces survive labelled ``filtered`` (C16); the
    accepted generation text and the Auto-QA summary are the two things labelled
    ``accepted``.

    With ``visibility=canonical`` the snapshot only exposes the accepted
    generation text: every other live field is an in-progress draft surface
    (thinking, auto-QA, preflight, QA, Arbiter, Gran Sabio) and a canonical
    subscriber asked not to see drafts, including on late join.
    """
    if visibility == Visibility.CANONICAL:
        phase_values = {"generation": session.get("last_generated_content")}
        phase_statuses = {"generation": ContentStatus.ACCEPTED}
    else:
        live_generation = session.get("generation_content")
        accepted_generation = session.get("last_generated_content")
        phase_values = {
            "auto_qa": session.get("auto_qa_content"),
            "preflight": session.get("preflight_content"),
            "generation": live_generation or accepted_generation,
            "thinking": session.get("thinking_content"),
            "qa": session.get("qa_content"),
            "arbiter": session.get("arbiter_content"),
            "gran_sabio": session.get("gransabio_content"),
        }
        filtered = _session_stopped_by_content_filter(session)
        live_status = (
            ContentStatus.FILTERED if filtered else ContentStatus.DRAFT
        )
        phase_statuses = {phase: live_status for phase in phase_values}
        # ``auto_qa_content`` never holds a draft: the planner writes it once,
        # AFTER validating the QA contract, and the live stream publishes that
        # same text labelled ``accepted``. A generation content-filter stop does
        # not retroactively filter a summary that was already validated.
        phase_statuses["auto_qa"] = ContentStatus.ACCEPTED
        if filtered:
            generation_status = ContentStatus.FILTERED
        elif not live_generation or live_generation == accepted_generation:
            # The live field is empty (so the text below comes from the accepted
            # snapshot) or holds exactly the body that was committed.
            generation_status = ContentStatus.ACCEPTED
        else:
            generation_status = ContentStatus.DRAFT
        phase_statuses["generation"] = generation_status

    snapshot: Dict[str, Dict[str, Any]] = {}
    for phase, value in phase_values.items():
        text_snapshot = _build_monitor_text_snapshot(value)
        if text_snapshot is not None:
            text_snapshot["content_status"] = phase_statuses[phase]
            snapshot[phase] = text_snapshot
    return snapshot


def _build_project_phase_event(
    *,
    event: str,
    phase: str,
    subphase: Optional[str] = None,
    session_id: Optional[str] = None,
    project_epoch: Optional[int] = None,
    request_name: Optional[str] = None,
    content: Optional[str] = None,
    is_thinking: Optional[bool] = None,
    status: Optional[str] = None,
    # Content contract fields (C0): honest label of what this content is.
    content_status: Optional[str] = None,
    iteration: Optional[int] = None,
    attempt_id: Optional[int] = None,
    sequence: Optional[int] = None,
    # Retry-specific fields
    attempt: Optional[int] = None,
    max_attempts: Optional[int] = None,
    reason: Optional[str] = None,
    retry_in_seconds: Optional[float] = None,
    is_api_error: Optional[bool] = None,
    provider: Optional[str] = None,
    # QA-specific fields for filtering
    qa_layer: Optional[str] = None,
    qa_model: Optional[str] = None,
    # Smart-edit specific fields
    edit_data: Optional[Dict[str, Any]] = None,
    # Free-form structured telemetry payload (e.g. tool-loop turn details).
    data: Optional[Dict[str, Any]] = None,
) -> str:
    """Create a JSON event string for project/phase streams.

    ``content_status`` labels the content itself (``draft`` | ``accepted`` |
    ``rejected`` | ``filtered``) and is orthogonal to ``status``, which carries
    session/project lifecycle. ``iteration`` and ``attempt_id`` identify which
    generation attempt the content belongs to, and ``sequence`` is monotonic
    per (session, phase) so a subscriber can detect dropped events.

    The ``data`` field carries free-form structured telemetry (e.g. tool-loop
    turn events from QA / Arbiter / GranSabio). If the serialized payload
    exceeds ``_PROJECT_PHASE_DATA_MAX_BYTES``, the field is replaced by a
    degraded ``{"truncated": True, "preview_keys": [...], "size_bytes": N}``
    summary and a warning is logged. The full payload is still available via
    the debugger DB (when ``debug_event_callback`` is bound at the caller).

    Raises:
        ValueError: if ``content_status`` is not a contract value. Consumers
            filter on it (``visibility=canonical``), so a typo must fail fast
            instead of emitting an unfilterable label.
    """
    if content_status is not None and content_status not in CONTENT_STATUSES:
        raise ValueError(
            f"Invalid content_status: {content_status!r}. Valid: {sorted(CONTENT_STATUSES)}"
        )
    obj: Dict[str, Any] = {
        "type": event,
        "phase": phase,
        "timestamp": int(time.time() * 1000),
    }
    if subphase:
        obj["subphase"] = subphase
    if session_id:
        obj["session_id"] = session_id
    if project_epoch is not None:
        obj["project_epoch"] = project_epoch
    if request_name:
        obj["request_name"] = request_name
    if status:
        obj["status"] = status
    if content is not None:
        obj["content"] = content
    if is_thinking is not None:
        obj["is_thinking"] = is_thinking
    # Content contract fields
    if content_status is not None:
        obj["content_status"] = content_status
    if iteration is not None:
        obj["iteration"] = iteration
    if attempt_id is not None:
        obj["attempt_id"] = attempt_id
    if sequence is not None:
        obj["sequence"] = sequence
    # Retry fields
    if attempt is not None:
        obj["attempt"] = attempt
    if max_attempts is not None:
        obj["max_attempts"] = max_attempts
    if reason is not None:
        obj["reason"] = reason
    if retry_in_seconds is not None:
        obj["retry_in_seconds"] = retry_in_seconds
    if is_api_error is not None:
        obj["is_api_error"] = is_api_error
    if provider is not None:
        obj["provider"] = provider
    # QA filter fields
    if qa_layer is not None:
        obj["qa_layer"] = qa_layer
    if qa_model is not None:
        obj["qa_model"] = qa_model
    # Smart-edit data
    if edit_data is not None:
        obj["edit_data"] = edit_data
    # Free-form telemetry data (size-guarded).
    if data is not None:
        try:
            serialized = json.dumps(data, ensure_ascii=True)
            size_bytes = len(serialized)
        except Exception:
            # If the payload cannot be serialized at all, degrade to a neutral
            # stub so telemetry never crashes the publisher.
            logger.warning(
                "publish_project_phase_chunk: data payload not JSON-serializable "
                "for phase=%s event=%s; degrading to stub",
                phase,
                event,
            )
            obj["data"] = {
                "truncated": True,
                "preview_keys": [],
                "size_bytes": 0,
            }
        else:
            if size_bytes <= _PROJECT_PHASE_DATA_MAX_BYTES:
                obj["data"] = data
            else:
                try:
                    preview_keys = list(data.keys())[:10]
                except AttributeError:
                    preview_keys = []
                logger.warning(
                    "publish_project_phase_chunk: data payload size %d bytes "
                    "exceeds %d limit for phase=%s event=%s; emitting preview",
                    size_bytes,
                    _PROJECT_PHASE_DATA_MAX_BYTES,
                    phase,
                    event,
                )
                obj["data"] = {
                    "truncated": True,
                    "preview_keys": preview_keys,
                    "size_bytes": size_bytes,
                }
    return json.dumps(obj, ensure_ascii=True)


async def publish_project_phase_chunk(
    project_id: Optional[str],
    phase: str,
    content: Optional[str],
    *,
    subphase: Optional[str] = None,
    session_id: Optional[str] = None,
    project_epoch: Optional[int] = None,
    request_name: Optional[str] = None,
    is_thinking: Optional[bool] = None,
    event: str = "chunk",
    status: Optional[str] = None,
    end_stream: bool = False,
    # Content contract fields (C0)
    content_status: Optional[str] = None,
    iteration: Optional[int] = None,
    attempt_id: Optional[int] = None,
    # Retry-specific fields
    attempt: Optional[int] = None,
    max_attempts: Optional[int] = None,
    reason: Optional[str] = None,
    retry_in_seconds: Optional[float] = None,
    is_api_error: Optional[bool] = None,
    provider: Optional[str] = None,
    # QA-specific fields for filtering
    qa_layer: Optional[str] = None,
    qa_model: Optional[str] = None,
    # Smart-edit specific fields
    edit_data: Optional[Dict[str, Any]] = None,
    # Free-form structured telemetry payload (size-guarded).
    data: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Broadcast a live event to all subscribers of a project/phase stream.

    - If end_stream=True, a sentinel is sent after the event to close the stream.
    - If the queue is full, the event is dropped to avoid blocking producers.
      Terminal events (``session_end``/``project_end``/``stream_end``) are the
      exception: they evict an older event rather than being dropped, because a
      subscriber that loses its terminal never learns the run finished.
    - Events with ``data`` > 8KB are truncated to a summary preview; the full
      payload is available via the debugger DB (when ``debug_event_callback``
      is bound at the caller site).

    Content labelling (C0): ``content_status`` says what the content IS
    (``draft`` | ``accepted`` | ``rejected`` | ``filtered``) and never replaces
    ``status``, which is session/project lifecycle. ``iteration`` and
    ``attempt_id`` locate the emission inside the pipeline. Events published
    with a ``session_id`` also carry a ``sequence`` that is monotonic per
    (session, phase).

    **Delivery is best effort**: a subscriber whose queue is full loses events
    silently at the transport level, which is why the sequence exists — a gap
    means "you missed something", never "nothing happened". Producers of live
    content must publish through ``core.content_stream.publish_content_event``
    instead of calling this function directly, so drafts are sampled and the
    debugger trace is persisted.
    """
    if not project_id:
        return

    terminal_event = event in {"session_end", "project_end", "stream_end"}
    try:
        project_state = await cancellation_registry.get_project_state(project_id)
        effective_project_epoch = project_epoch
        if effective_project_epoch is None and session_id:
            identity = await cancellation_registry.get_session_project_identity(session_id)
            if identity.get("project_id") and identity.get("project_id") != project_id:
                return
            effective_project_epoch = identity.get("project_epoch")
        if effective_project_epoch is None and session_id:
            session = active_sessions.get(session_id)
            if session and session.get("project_id") == project_id:
                effective_project_epoch = session.get("project_epoch")
        if effective_project_epoch is None:
            return
        if project_state.epoch != effective_project_epoch:
            return
        if not terminal_event:
            if session_id and await cancellation_registry.is_cancelled(session_id):
                return
            if project_state.cancelled or project_state.hard_stop_in_progress:
                return
    except Exception:
        logger.debug("Unable to evaluate project/session publish barrier", exc_info=True)
        return

    lock = project_phase_streams_lock
    targets: List[asyncio.Queue[str]] = []

    if lock is None:
        phase_map = project_phase_streams.get(project_id)
        if phase_map:
            targets = list(phase_map.get(phase, []))
    else:
        async with lock:
            phase_map = project_phase_streams.get(project_id)
            if phase_map:
                targets = list(phase_map.get(phase, []))

    if not targets:
        return

    sequence = _next_content_sequence(session_id, phase) if session_id else None

    payload = _build_project_phase_event(
        event=event,
        phase=phase,
        subphase=subphase,
        session_id=session_id,
        project_epoch=effective_project_epoch,
        request_name=request_name,
        content=content,
        is_thinking=is_thinking,
        status=status,
        content_status=content_status,
        iteration=iteration,
        attempt_id=attempt_id,
        sequence=sequence,
        attempt=attempt,
        max_attempts=max_attempts,
        reason=reason,
        retry_in_seconds=retry_in_seconds,
        is_api_error=is_api_error,
        provider=provider,
        qa_layer=qa_layer,
        qa_model=qa_model,
        edit_data=edit_data,
        data=data,
    )

    for q in targets:
        if end_stream:
            event_enqueued = _put_project_phase_queue_item(q, payload)
            sentinel_enqueued = _put_project_phase_queue_item(q, None)
            if not event_enqueued or not sentinel_enqueued:
                logger.debug("Unable to enqueue project-phase close event for project %s phase %s", project_id, phase)
            continue
        if terminal_event:
            # A terminal that does NOT close the channel (``session_end``: the
            # phase stays open for sibling sessions) is still the only terminal
            # a session-scoped subscriber gets. Dropping it under backpressure
            # would leave that subscriber open until the project ends, so it
            # evicts an older event instead of being dropped itself.
            if not _put_project_phase_terminal_item(q, payload):
                logger.debug(
                    "Unable to enqueue project-phase terminal %s for project %s phase %s",
                    event,
                    project_id,
                    phase,
                )
            continue
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            logger.debug("Dropping project-phase event (queue full) for project %s phase %s", project_id, phase)


def _put_project_phase_queue_item(q: asyncio.Queue[str], item: Optional[str]) -> bool:
    """Best-effort queue put that preserves terminal sentinels under backpressure."""
    try:
        q.put_nowait(item)  # type: ignore[arg-type]
        return True
    except asyncio.QueueFull:
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            return False
        try:
            q.put_nowait(item)  # type: ignore[arg-type]
            return True
        except asyncio.QueueFull:
            return False


def _put_project_phase_terminal_item(q: asyncio.Queue[str], item: str) -> bool:
    """Enqueue a non-closing terminal, evicting an older event if needed.

    Same eviction as ``_put_project_phase_queue_item`` with one guarantee added:
    a close sentinel (``None``) already queued is NEVER the item evicted. That
    sentinel is what ends the stream for good (§4); trading it for a
    ``session_end`` would leave the subscriber hanging forever instead of one
    event short.
    """
    try:
        q.put_nowait(item)
        return True
    except asyncio.QueueFull:
        pass
    try:
        evicted = q.get_nowait()
    except asyncio.QueueEmpty:
        return False
    if evicted is None:
        # The head is a close sentinel: put it back (the slot is free now) and
        # give up on the terminal. The stream is already closing anyway.
        try:
            q.put_nowait(evicted)  # type: ignore[arg-type]
        except asyncio.QueueFull:
            logger.error(
                "Lost a project-phase close sentinel while enqueueing a terminal"
            )
        return False
    try:
        q.put_nowait(item)
        return True
    except asyncio.QueueFull:
        return False


def _put_project_status_queue_item(q: asyncio.Queue[str], item: Optional[str]) -> bool:
    """Best-effort status queue put that preserves terminal stream_end sentinels."""
    return _put_project_phase_queue_item(q, item)


async def publish_project_session_end(
    project_id: Optional[str],
    session_id: str,
    status: str,
    request_name: Optional[str] = None,
    project_epoch: Optional[int] = None,
) -> None:
    """Publish a session_end event to every channel of a project.

    Pending draft buffers are flushed first (C0.4): a terminal event must never
    overtake the content it terminates, and the debugger trace of the session
    is closed here even when nobody was subscribed.

    The terminal is fanned out over the eight content phases AND over the status
    channel, so every subscriber of the session learns the session ended
    whatever it subscribed to (C9).
    """
    if not project_id:
        return
    from content_stream import flush_content_events

    await flush_content_events(session_id)
    phases = ["auto_qa", "preflight", "generation", "qa", "arbiter", "smart_edit", "consensus", "gran_sabio"]
    for phase in phases:
        await publish_project_phase_chunk(
            project_id,
            phase,
            content=None,
            session_id=session_id,
            project_epoch=project_epoch,
            request_name=request_name,
            event="session_end",
            status=status,
            end_stream=False,
        )
    await _publish_status_channel_session_end(
        project_id,
        session_id,
        status,
        request_name,
        project_epoch,
    )


async def _publish_status_channel_session_end(
    project_id: str,
    session_id: str,
    status: str,
    request_name: Optional[str],
    project_epoch: Optional[int],
) -> None:
    """Deliver the session terminal to the project STATUS subscribers (C9).

    The status channel keeps its own subscription registry, so the content-phase
    fan-out never reaches it. Without this copy a ``phases=status`` subscription
    would have no session terminal to close on and would live until the project
    itself ends.

    The payload is session-scoped on purpose - it carries no project aggregate -
    so a session-scoped adapter can tell whose terminal it is and never mistakes
    a sibling's terminal for its own.
    """
    if project_epoch is not None:
        project_state = await cancellation_registry.get_project_state(project_id)
        if project_state.epoch != project_epoch:
            return

    lock = project_status_streams_lock
    targets: List[asyncio.Queue[str]] = []

    if lock is None:
        targets = list(project_status_streams.get(project_id, []))
    else:
        async with lock:
            targets = list(project_status_streams.get(project_id, []))

    if not targets:
        return

    payload: Dict[str, Any] = {
        "type": "session_end",
        "phase": "status",
        "session_id": session_id,
        "status": status,
        "timestamp": int(time.time() * 1000),
    }
    if project_epoch is not None:
        payload["project_epoch"] = project_epoch
    if request_name:
        payload["request_name"] = request_name
    payload_str = json.dumps(payload, ensure_ascii=True)

    for q in targets:
        # A terminal must survive backpressure: the queue helper evicts the
        # oldest pending event instead of dropping the end of the session.
        if not _put_project_status_queue_item(q, payload_str):
            logger.debug(
                "Unable to enqueue status session_end for project %s session %s",
                project_id,
                session_id,
            )


def queue_project_session_end(session: Dict[str, Any], session_id: str, status: str) -> None:
    """Schedule session_end events without blocking current flow."""
    project_id = session.get("project_id")
    if not project_id:
        return
    request_name = session.get("request_name")
    project_epoch = session.get("project_epoch")
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        logger.debug("Unable to schedule project session end event (no running loop)")
        return
    task = loop.create_task(
        publish_project_session_end(
            project_id,
            session_id,
            status,
            request_name,
            project_epoch,
        ),
        name=f"project-session-end:{project_id}:{session_id}",
    )
    _track_background_task(task, _project_session_end_tasks)
    task.add_done_callback(_log_background_task_result)


async def subscribe_project_status(project_id: str) -> asyncio.Queue[str]:
    """Register a subscriber queue for project-level status updates."""
    queue: asyncio.Queue[str] = asyncio.Queue(maxsize=500)
    if not project_id:
        return queue

    lock = project_status_streams_lock
    if lock is None:
        project_status_streams.setdefault(project_id, []).append(queue)
        return queue

    async with lock:
        project_status_streams.setdefault(project_id, []).append(queue)
    return queue


async def unsubscribe_project_status(project_id: str, queue: asyncio.Queue[str]) -> None:
    """Remove a subscriber queue from project status stream."""
    if not project_id:
        return

    lock = project_status_streams_lock
    if lock is None:
        subscribers = project_status_streams.get(project_id, [])
        if queue in subscribers:
            subscribers.remove(queue)
        if not subscribers:
            project_status_streams.pop(project_id, None)
        return

    async with lock:
        subscribers = project_status_streams.get(project_id, [])
        if queue in subscribers:
            subscribers.remove(queue)
        if not subscribers:
            project_status_streams.pop(project_id, None)


async def publish_project_status_event(
    project_id: Optional[str],
    session_id: str,
    event_type: str = "status_change",
    expected_project_epoch: Optional[int] = None,
) -> None:
    """Broadcast a project status update to all subscribers."""
    if not project_id:
        return

    if expected_project_epoch is not None:
        project_state = await cancellation_registry.get_project_state(project_id)
        if project_state.epoch != expected_project_epoch:
            return

    lock = project_status_streams_lock
    targets: List[asyncio.Queue[str]] = []

    if lock is None:
        targets = list(project_status_streams.get(project_id, []))
    else:
        async with lock:
            targets = list(project_status_streams.get(project_id, []))

    if not targets:
        return

    status_data = await get_project_status(project_id)
    event_payload = {
        "type": event_type,
        "timestamp": int(time.time() * 1000),
        "trigger_session": session_id,
        "project": status_data,
    }
    payload_str = json.dumps(event_payload, ensure_ascii=True, default=str)

    for q in targets:
        try:
            q.put_nowait(payload_str)
        except asyncio.QueueFull:
            logger.debug("Dropping project status event (queue full) for project %s", project_id)


async def close_project_status_stream(
    project_id: str,
    reason: str = "project_ended",
    expected_project_epoch: Optional[int] = None,
) -> None:
    """Send stream_end and close all project status subscribers."""
    if not project_id:
        return

    if expected_project_epoch is not None:
        project_state = await cancellation_registry.get_project_state(project_id)
        if project_state.epoch != expected_project_epoch:
            return

    lock = project_status_streams_lock
    targets: List[asyncio.Queue[str]] = []

    if lock is None:
        targets = list(project_status_streams.get(project_id, []))
    else:
        async with lock:
            targets = list(project_status_streams.get(project_id, []))

    if not targets:
        return

    final_event = {
        "type": "stream_end",
        "timestamp": int(time.time() * 1000),
        "reason": reason,
    }
    final_str = json.dumps(final_event, ensure_ascii=True)

    for q in targets:
        final_enqueued = _put_project_status_queue_item(q, final_str)
        sentinel_enqueued = _put_project_status_queue_item(q, None)
        if not final_enqueued or not sentinel_enqueued:
            logger.debug("Unable to close status stream queue for project %s", project_id)


async def _publish_coalesced_project_status(project_id: str) -> None:
    """Drain pending status snapshots for a project, publishing only the latest.

    Waits one loop tick so that bursts of session mutations collapse into a
    single ``get_project_status`` rebuild instead of one task per update.
    """
    await asyncio.sleep(0)
    while True:
        pending = _project_status_event_pending.pop(project_id, None)
        if pending is None:
            return
        session_id, event_type, project_epoch = pending
        await publish_project_status_event(
            project_id,
            session_id,
            event_type,
            expected_project_epoch=project_epoch,
        )


def _clear_project_status_publisher(project_id: str, task: asyncio.Task) -> None:
    """Forget a finished publisher task unless it was already replaced."""
    if _project_status_event_tasks.get(project_id) is task:
        _project_status_event_tasks.pop(project_id, None)


def queue_project_status_event(session: Dict[str, Any], session_id: str, event_type: str = "status_change") -> None:
    """Schedule a coalesced project-level status update without blocking.

    At most one publisher task runs per project; repeated updates while it is
    pending simply overwrite the snapshot it will publish, so a burst of N
    mutations produces a single ``get_project_status`` rebuild. Tasks are
    tracked and their results logged like the other lifecycle tasks.
    """
    project_id = session.get("project_id")
    if not project_id:
        return
    _project_status_event_pending[project_id] = (
        session_id,
        event_type,
        session.get("project_epoch"),
    )
    publisher = _project_status_event_tasks.get(project_id)
    if publisher is not None and not publisher.done():
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        _project_status_event_pending.pop(project_id, None)
        logger.debug("Unable to schedule project status event (no running loop)")
        return
    task = loop.create_task(
        _publish_coalesced_project_status(project_id),
        name=f"project-status-event:{project_id}",
    )
    _project_status_event_tasks[project_id] = task
    _track_background_task(task, _project_status_event_task_set)
    task.add_done_callback(_log_background_task_result)
    task.add_done_callback(
        lambda _done, pid=project_id, publisher_task=task: _clear_project_status_publisher(
            pid, publisher_task
        )
    )


def update_session_status(
    session: Dict[str, Any],
    session_id: str,
    status: "GenerationStatus",
    phase: Optional[str] = None,
) -> None:
    """Set session status (and optional phase) and trigger project status hook."""
    final_status_values = {
        GenerationStatus.COMPLETED.value,
        GenerationStatus.REJECTED.value,
        GenerationStatus.FAILED.value,
        GenerationStatus.CANCELLED.value,
    }
    current_status = session.get("status")
    if isinstance(current_status, GenerationStatus):
        current_value = current_status.value
    elif current_status is None:
        current_value = None
    else:
        current_value = str(current_status)
    next_value = status.value if isinstance(status, GenerationStatus) else str(status)
    if _is_hard_cancel_sealed(session) and next_value != GenerationStatus.CANCELLED.value:
        session["late_writes_blocked"] = session.get("late_writes_blocked", 0) + 1
        logger.debug(
            "Ignoring status transition after hard stop for session %s: %s -> %s",
            session_id,
            current_value,
            next_value,
        )
        return
    # Terminal states are sticky, except that a soft-cancelled session must be
    # allowed to record a real teardown error as FAILED (audit DOC-03).
    cancelled_to_failed_with_error = (
        current_value == GenerationStatus.CANCELLED.value
        and next_value == GenerationStatus.FAILED.value
        and bool(session.get("error"))
    )
    if (
        current_value in final_status_values
        and next_value != current_value
        and not cancelled_to_failed_with_error
    ):
        logger.warning(
            "Ignoring status transition for terminal session %s: %s -> %s",
            session_id,
            current_value,
            next_value,
        )
        return
    session["status"] = status
    if next_value in final_status_values:
        # Expiration of terminal sessions is measured from the moment they
        # reach the terminal state, never from session creation (audit GEN-01).
        session["completed_at"] = datetime.now()
    if phase is not None:
        session["current_phase"] = phase
        set_console_phase(phase)
    queue_project_status_event(session, session_id)
    queue_debug_session_transition(
        session_id,
        status=next_value,
        phase=session.get("current_phase"),
    )


def update_session_phase(session: Dict[str, Any], session_id: str, phase: str) -> None:
    """Set current phase and trigger project status hook."""
    session["current_phase"] = phase
    set_console_phase(phase)
    queue_project_status_event(session, session_id)
    queue_debug_session_transition(
        session_id,
        status=_status_to_debug_value(session.get("status")),
        phase=phase,
    )


def update_session_iteration(session: Dict[str, Any], session_id: str, iteration: int) -> None:
    """Set current iteration and trigger project status hook."""
    session["current_iteration"] = iteration
    queue_project_status_event(session, session_id)


def update_qa_progress_reset(
    session: Dict[str, Any],
    session_id: str,
    total_evaluations: int,
) -> None:
    """Reset QA progress tracking for a new QA phase.

    Clears the per-evaluation bookkeeping (completion keys and stream
    headers) so a new QA run starts from zero instead of inheriting the
    keys of the previous one.
    """
    session["qa_evaluations_total"] = total_evaluations
    session["qa_evaluations_completed"] = 0
    session["qa_completed_evaluations"] = {}
    session["qa_stream_headers"] = {}
    session["current_qa_model"] = None
    session["current_qa_layer"] = None
    queue_project_status_event(session, session_id)


def update_qa_evaluation_started(session: Dict[str, Any], session_id: str, model: str, layer: str) -> None:
    """Track the QA evaluation just dispatched and emit an event on change.

    QA evaluations run CONCURRENTLY (the scheduler dispatches its slots
    behind a semaphore and gathers them), so ``current_qa_model`` and
    ``current_qa_layer`` are a single value that cannot represent all the
    evaluations in flight: their semantics are "last dispatched". The real
    per-model/per-layer live detail travels with the QA content chunks,
    which carry ``qa_model``/``qa_layer`` on every emission.
    """
    prev_model = session.get("current_qa_model")
    prev_layer = session.get("current_qa_layer")
    if prev_model == model and prev_layer == layer:
        return
    session["current_qa_model"] = model
    session["current_qa_layer"] = layer
    queue_project_status_event(session, session_id)


def update_qa_evaluation_completed(
    session: Dict[str, Any],
    session_id: str,
    evaluation_key: str,
) -> None:
    """Count one finished QA evaluation exactly once.

    Completion is reported by the QA scheduler lifecycle (dispatch/finish),
    not by streamed chunks, so it must be idempotent: an evaluation can
    finish through retries, through an exception, or without ever emitting a
    chunk, and every one of those paths reports the same
    ``evaluation_key``. The keys are kept in a plain dict (never a set) so
    the session state stays JSON-serializable.
    """
    completed = session.get("qa_completed_evaluations")
    if not isinstance(completed, dict):
        completed = {}
        session["qa_completed_evaluations"] = completed
    if evaluation_key in completed:
        return
    completed[evaluation_key] = True
    session["qa_evaluations_completed"] = len(completed)
    queue_project_status_event(session, session_id)


def claim_qa_stream_header(
    session: Dict[str, Any],
    model: Optional[str],
    layer: Optional[str],
) -> bool:
    """Return True the first time a (model, layer) pair streams QA content.

    The header that labels QA text in the flat session surface must be keyed
    per (model, layer): concurrent evaluations interleave their chunks, so a
    shared counter would label whichever evaluation streamed first and leave
    the rest of the text unattributed.
    """
    headers = session.get("qa_stream_headers")
    if not isinstance(headers, dict):
        headers = {}
        session["qa_stream_headers"] = headers
    key = f"{model or ''}::{layer or ''}"
    if key in headers:
        return False
    headers[key] = True
    return True


def update_consensus_result(
    session: Dict[str, Any],
    session_id: str,
    score: Optional[float],
    approved: bool = False,
) -> None:
    """Store consensus score, approval flag, clear QA tracking, and trigger hook."""
    session["last_consensus_score"] = score
    if approved:
        session["approved"] = True
    session["current_qa_model"] = None
    session["current_qa_layer"] = None
    queue_project_status_event(session, session_id)


def cleanup_session_sidecars(session_id: str) -> None:
    """Release per-session auxiliary state after the session is removed."""
    reset_session_event_sequences(session_id)

    try:
        from content_stream import discard_session_content_state

        discard_session_content_state(session_id)
    except Exception as exc:
        logger.warning("Failed to release content stream state for session %s: %s", session_id, exc)

    try:
        get_tracker().clear_session(session_id)
    except Exception as exc:
        logger.warning("Failed to clear deal-breaker tracker state for session %s: %s", session_id, exc)

    try:
        if qa_engine is not None:
            clear_state = getattr(qa_engine, "clear_session_state", None)
            if callable(clear_state):
                clear_state(session_id)
            else:
                getattr(qa_engine, "_qa_failure_tracker", {}).pop(session_id, None)
    except Exception as exc:
        logger.warning("Failed to clear QA runtime state for session %s: %s", session_id, exc)


async def _get_active_session_count() -> int:
    """Return active session count using the shared lock when available."""
    lock = active_sessions_lock
    if lock is None:
        return len(active_sessions)
    async with lock:
        return len(active_sessions)


async def _sweep_zombie_session(session_id: str, *, max_age_seconds: float) -> bool:
    """Cooperatively cancel a non-terminal session idle beyond the worst case.

    Defensive sweep for sessions whose admission or pipeline died without
    reaching a terminal state (audit GEN-02): requests a soft cancel first so
    stuck provider calls close, then forces the cancelled terminal state so
    the regular expiry path releases the session and its registry entry.
    """
    try:
        await cancellation_registry.request_soft_cancel(session_id)
    except Exception:
        logger.exception("Zombie sweep: soft cancel failed for session %s", session_id)

    def _mark_cancelled(session: Dict[str, Any]) -> bool:
        if is_terminal_session(session):
            return False
        apply_session_cancelled_state(
            session,
            session_id,
            cancel_mode=CancelMode.SOFT.value,
            reason=(
                "Session expired: no activity for more than "
                f"{int(max_age_seconds)}s (zombie sweep)"
            ),
            hard=False,
        )
        return True

    marked = await mutate_session(session_id, _mark_cancelled)
    if marked:
        logger.warning(
            "Zombie sweep: cancelled non-terminal session %s idle beyond %ds",
            session_id,
            int(max_age_seconds),
        )
    return bool(marked)


async def perform_session_cleanup() -> Dict[str, Any]:
    """Remove expired sessions and trim verbose logs respecting configuration."""
    lock = active_sessions_lock
    now = datetime.now()
    timeout_seconds = getattr(config, 'SESSION_TIMEOUT', 3600)
    max_entries = max(1, getattr(config, 'VERBOSE_MAX_ENTRIES', 100))
    if timeout_seconds <= 0 and max_entries <= 0:
        return {
            "expired_count": 0,
            "trimmed_log_count": 0,
            "remaining_sessions": await _get_active_session_count(),
        }

    # Non-terminal sessions idle far beyond the worst-case silent window of a
    # single provider call are zombies (audit GEN-02): their admission or
    # pipeline died without reaching a terminal state. They are cancelled
    # cooperatively and forced into a terminal state below.
    call_timeout_seconds = max(1, getattr(config, 'REQUEST_TIMEOUT', 12000))
    zombie_age_seconds = max(
        timeout_seconds * _ZOMBIE_SESSION_AGE_MULTIPLIER,
        call_timeout_seconds * _ZOMBIE_SESSION_CALL_TIMEOUT_MULTIPLIER,
    )

    expired_sessions: List[str] = []
    zombie_sessions: List[str] = []
    trimmed_logs: List[tuple[str, int]] = []
    remaining_sessions = 0

    def _cleanup_sessions(items):
        nonlocal expired_sessions, zombie_sessions, trimmed_logs
        for session_id, session in items:
            status = session.get('status')
            is_final = status in {
                GenerationStatus.COMPLETED,
                GenerationStatus.REJECTED,
                GenerationStatus.FAILED,
                GenerationStatus.CANCELLED
            }
            # Terminal sessions expire from the moment they reached the
            # terminal state (completed_at) or their last activity, never from
            # creation (audit GEN-01); sessions predating completed_at fall
            # back to last_activity_at and then created_at.
            if is_final:
                reference_at = (
                    session.get('completed_at')
                    or session.get('last_activity_at')
                    or session.get('created_at')
                )
            else:
                reference_at = session.get('last_activity_at') or session.get('created_at')
            if isinstance(reference_at, datetime):
                try:
                    age_seconds = (now - reference_at).total_seconds()
                except Exception:
                    age_seconds = timeout_seconds + 1
                if is_final and timeout_seconds > 0 and age_seconds > timeout_seconds:
                    expired_sessions.append(session_id)
                    continue
                if not is_final and age_seconds > zombie_age_seconds:
                    zombie_sessions.append(session_id)
                    continue

            # Trimming only ever drops the OLDEST entries, which is what keeps
            # the C12 cursor honest: 'verbose_log_next_offset' counts every
            # entry ever appended and is never rewound, so the base offset
            # reported by /status (next_offset - len(verbose_log)) advances by
            # exactly trim_count here, the same way it does on the append path.
            verbose_log = session.get('verbose_log')
            if isinstance(verbose_log, list) and len(verbose_log) > max_entries:
                trim_count = len(verbose_log) - max_entries
                session['verbose_log'] = verbose_log[-max_entries:]
                trimmed_logs.append((session_id, trim_count))

    if lock is None:
        _cleanup_sessions(list(active_sessions.items()))
        for session_id in expired_sessions:
            active_sessions.pop(session_id, None)
            cleanup_session_sidecars(session_id)
        remaining_sessions = len(active_sessions)
    else:
        async with lock:
            _cleanup_sessions(list(active_sessions.items()))
            for session_id in expired_sessions:
                active_sessions.pop(session_id, None)
                cleanup_session_sidecars(session_id)
            remaining_sessions = len(active_sessions)

    for session_id in expired_sessions:
        await cancellation_registry.unregister_session(session_id)

    zombies_swept = 0
    for session_id in zombie_sessions:
        if await _sweep_zombie_session(session_id, max_age_seconds=zombie_age_seconds):
            zombies_swept += 1

    reservation_ttl = timeout_seconds if timeout_seconds > 0 else 3600
    reservation_ttl = max(60, reservation_ttl)
    reservation_cutoff = time.monotonic() - reservation_ttl
    active_project_ids = {
        session.get("project_id")
        for session in active_sessions.values()
        if session.get("project_id")
    }
    stale_reservations = [
        project_id
        for project_id, reserved_at in _reserved_project_id_timestamps.items()
        if reserved_at <= reservation_cutoff and project_id not in active_project_ids
    ]
    for project_id in stale_reservations:
        reserved_project_ids.discard(project_id)
        _reserved_project_id_timestamps.pop(project_id, None)

    await cancellation_registry.cleanup_inactive_projects()

    if expired_sessions:
        logger.info('Cleaned up %d expired session(s)', len(expired_sessions))
        logger.debug('Expired session ids removed: %s', ', '.join(expired_sessions))
    if trimmed_logs:
        summary = ', '.join(f"{sid} (-{count})" for sid, count in trimmed_logs)
        logger.debug('Trimmed verbose logs: %s', summary)

    return {
        "expired_count": len(expired_sessions),
        "zombie_count": zombies_swept,
        "trimmed_log_count": len(trimmed_logs),
        "remaining_sessions": remaining_sessions,
    }


async def session_cleanup_loop() -> None:
    """Periodic background task that performs session maintenance with idle cadence."""
    interval = max(1, getattr(config, 'SESSION_CLEANUP_INTERVAL', 300))
    idle_after_empty_checks = max(1, getattr(config, 'SESSION_CLEANUP_IDLE_EMPTY_CHECKS', 3))
    idle_interval = max(interval, getattr(config, 'SESSION_CLEANUP_IDLE_INTERVAL', 3600))
    empty_checks = 0
    last_activity_counter = _session_cleanup_activity_counter
    logger.info(
        'Session cleanup loop started (interval=%ss, idle_interval=%ss, idle_after_empty_checks=%s)',
        interval,
        idle_interval,
        idle_after_empty_checks,
    )
    try:
        while True:
            idle_wait = empty_checks >= idle_after_empty_checks
            wait_seconds = idle_interval if idle_wait else interval
            woke_for_activity = await _wait_for_session_cleanup_interval(
                wait_seconds,
                wakeable=idle_wait,
            )
            if idle_wait and woke_for_activity:
                logger.info('Session cleanup loop resumed from idle after new session activity')

            try:
                cleanup_result = await perform_session_cleanup()
            except Exception as exc:
                logger.exception('Session cleanup iteration failed: %s', exc)
                empty_checks = 0
                continue

            current_activity_counter = _session_cleanup_activity_counter
            had_session_activity = current_activity_counter != last_activity_counter or woke_for_activity
            last_activity_counter = current_activity_counter
            did_cleanup_work = (
                cleanup_result.get("expired_count", 0) > 0
                or cleanup_result.get("trimmed_log_count", 0) > 0
            )
            remaining_sessions = cleanup_result.get("remaining_sessions", 0)

            if remaining_sessions == 0 and not did_cleanup_work and not had_session_activity:
                empty_checks += 1
                if empty_checks == idle_after_empty_checks:
                    logger.info(
                        'Session cleanup loop entering idle cadence '
                        '(idle_interval=%ss after %d empty check(s))',
                        idle_interval,
                        empty_checks,
                    )
            else:
                empty_checks = 0
    except asyncio.CancelledError:
        logger.info('Session cleanup loop cancelled')
        raise


# --- Project Status Utilities ---

def is_monitor_session_active(status: str, phase: str) -> bool:
    """Classify live monitor activity without reviving a terminal session."""
    return status not in ("completed", "rejected", "failed", "error", "cancelled") and (
        status in ("generating", "qa_evaluation", "consensus", "gran_sabio_review", "running", "initializing")
        or phase in ("inline_deal_breaker_review", "gran_sabio_review", "gran_sabio_regeneration")
    )


async def get_project_status(
    project_id: str,
    *,
    include_content_snapshot: bool = False,
    visibility: str = Visibility.FULL,
) -> dict:
    """
    Retrieve the status of all sessions belonging to a project.

    ``visibility`` mirrors the stream parameter (C0.6): with ``canonical`` the
    optional content snapshot only carries accepted content, so a late-joining
    canonical subscriber never receives drafts through the initial snapshot.

    Returns a JSON-serializable dict with the structure:
    {
        "project_id": str,
        "status": "idle" | "running" | "completed" | "rejected" | "failed" | "cancelled",
        "sessions": [...],
        "summary": { "total_sessions": int, "active_sessions": int, "completed_sessions": int }
    }
    """
    from word_count_utils import count_words  # Avoid circular import

    project_state = await cancellation_registry.get_project_state(project_id)
    sessions_data = []
    active_count = 0
    completed_count = 0
    cancelled_count = 0
    last_status: Optional[str] = None
    last_activity: Optional[datetime] = None

    lock = active_sessions_lock

    def _extract_session_data(items):
        nonlocal active_count, completed_count, cancelled_count, last_status, last_activity
        for session_id, session in items:
            if session.get("project_id") != project_id:
                continue

            request = session.get("request")
            status_enum = session.get("status")
            status_str = status_enum.value if hasattr(status_enum, "value") else str(status_enum)

            # Determine phase
            phase = session.get("current_phase", "initializing")
            session_active = is_monitor_session_active(status_str, phase)

            # Check activity time
            activity_at = session.get("last_activity_at") or session.get("created_at")
            if activity_at and (last_activity is None or activity_at > last_activity):
                last_activity = activity_at
                last_status = status_str

            # Count session states
            if status_str in ("completed",):
                completed_count += 1
            elif status_str == "cancelled":
                cancelled_count += 1
            elif session_active:
                active_count += 1

            # Get generation info
            content = session.get("last_generated_content")
            content_length = session.get("last_generated_content_length")
            word_count = session.get("last_generated_content_word_count")
            if not content:
                content = session.get("generation_content") or ""
                content_length = session.get("generation_content_length")
                word_count = session.get("generation_content_word_count")
            if content_length is None or (content and content_length == 0):
                content_length = len(content)
            if word_count is None or (content and word_count == 0):
                word_count = count_words(content) if content else 0

            # Get QA info
            qa_models_raw = session.get("qa_models_config") or []
            qa_model_names = []
            for m in qa_models_raw:
                if isinstance(m, str):
                    qa_model_names.append(m)
                elif hasattr(m, "model"):
                    qa_model_names.append(m.model)
                elif isinstance(m, dict):
                    qa_model_names.append(m.get("model", "unknown"))

            qa_layer_names = session.get("qa_layer_names") or []

            # Current QA progress
            current_qa_model = session.get("current_qa_model")
            current_qa_layer = session.get("current_qa_layer")
            qa_completed = session.get("qa_evaluations_completed", 0)
            qa_total = session.get("qa_evaluations_total", 0)

            # Consensus info
            last_consensus = session.get("last_consensus_score")
            min_required = session.get("min_global_score", 8.0)
            approved = session.get("approved", False)

            # Gran Sabio info
            gran_sabio_active = session_active and (
                status_str == "gran_sabio_review"
                or phase in ("inline_deal_breaker_review", "gran_sabio_review", "gran_sabio_regeneration")
            )
            gran_sabio_model = session.get("gran_sabio_model", "")
            escalation_count = session.get("gran_sabio_escalation_count", 0)

            session_info = {
                "session_id": session_id,
                "request_name": session.get("request_name"),
                "status": status_str,
                "phase": phase,
                "iteration": session.get("current_iteration", 0),
                "max_iterations": session.get("max_iterations", 0),
                "started_at": session.get("created_at").isoformat() if session.get("created_at") else None,
                "generation": {
                    "model": request.generator_model if request else None,
                    "content_length": content_length,
                    "word_count": word_count,
                },
                "qa": {
                    "models": qa_model_names,
                    "layers": qa_layer_names,
                    "current_model": current_qa_model,
                    "current_layer": current_qa_layer,
                    "progress": {
                        "completed": qa_completed,
                        "total": qa_total,
                    },
                },
                "consensus": {
                    "last_score": last_consensus,
                    "min_required": min_required,
                    "approved": approved,
                },
                "gran_sabio": {
                    "active": gran_sabio_active,
                    "model": gran_sabio_model,
                    "escalation_count": escalation_count,
                },
            }
            final_result = session.get("final_result") or {}
            provider_error = (
                final_result.get("provider_error")
                if isinstance(final_result, dict)
                else None
            ) or session.get("provider_error")
            failure_reason = (
                final_result.get("failure_reason")
                if isinstance(final_result, dict)
                else None
            ) or session.get("error")
            if failure_reason:
                session_info["failure_reason"] = failure_reason
            if isinstance(provider_error, dict):
                session_info["provider_error"] = provider_error
                session_info["error_type"] = (
                    final_result.get("error_type")
                    if isinstance(final_result, dict)
                    else None
                ) or session.get("error_type", "provider_error")
                session_info["error_code"] = (
                    final_result.get("error_code")
                    if isinstance(final_result, dict)
                    else None
                ) or session.get("error_code") or provider_error.get("kind")
            for key in (
                "error_type",
                "error_code",
                "finish_reason",
                "prompt_block_reason",
                "native_finish_reason",
                "json_validation",
            ):
                value = (
                    final_result.get(key)
                    if isinstance(final_result, dict)
                    else None
                ) or session.get(key)
                if value:
                    session_info[key] = value
            output_truncated = (
                final_result.get("output_truncated")
                if isinstance(final_result, dict)
                and final_result.get("output_truncated") is not None
                else session.get("output_truncated")
            )
            if output_truncated is not None:
                session_info["output_truncated"] = output_truncated
            if include_content_snapshot:
                content_snapshot = _build_monitor_content_snapshot(session, visibility=visibility)
                if content_snapshot:
                    session_info["content_snapshot"] = content_snapshot
            sessions_data.append(session_info)

    if lock is None:
        _extract_session_data(list(active_sessions.items()))
    else:
        async with lock:
            _extract_session_data(list(active_sessions.items()))

    # Determine overall project status
    total_sessions = len(sessions_data)
    if project_state.hard_stop_in_progress:
        project_status = "cancelling"
    elif project_state.cancelled:
        project_status = "cancelled"
    elif total_sessions == 0:
        # Check if project is reserved but idle
        if project_id in reserved_project_ids:
            project_status = "idle"
        else:
            project_status = "idle"
    elif active_count > 0:
        project_status = "running"
    elif last_status == "completed":
        project_status = "completed"
    elif last_status == "rejected":
        project_status = "rejected"
    elif last_status in ("failed", "error"):
        project_status = "failed"
    elif last_status == "cancelled":
        project_status = "cancelled"
    else:
        project_status = "idle"

    return {
        "project_id": project_id,
        "status": project_status,
        "cancel_mode": project_state.cancel_mode,
        "project_epoch": project_state.epoch,
        "sessions": sessions_data,
        "summary": {
            "total_sessions": total_sessions,
            "active_sessions": active_count,
            "completed_sessions": completed_count,
            "cancelled_sessions": cancelled_count,
        },
    }
