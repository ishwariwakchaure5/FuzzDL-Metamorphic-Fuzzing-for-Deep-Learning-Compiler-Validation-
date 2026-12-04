"""FastAPI orchestration server for FuzzDL v2."""

from __future__ import annotations

import asyncio
import copy
import io
import math
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.delta_debugger import DeltaDebugger
from backend.detector import DivergenceDetector
from backend.executor import InvalidMutantError, ORTBackend, PipelineExecutor
from backend.ingestor import ONNXIngestor
from backend.models import MutationRecord
from backend.transformations import GuidedMutator, HeuristicEngine

app = FastAPI(title="FuzzDL API", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_jobs: dict[str, dict[str, Any]] = {}


def _is_fatal_runtime_error(exc: Exception) -> bool:
    """Identify ONNX Runtime fatal crashes that should abort only the session."""
    text = str(exc)
    if "Fatal error" in text:
        return True

    # Match explicit runtime exception class when available from ORT bindings.
    cls = exc.__class__
    if (
        cls.__name__ == "RuntimeException"
        and cls.__module__ == "onnxruntime.capi.onnxruntime_pybind11_state"
    ):
        return True
    return False


def _default_heuristic_engine() -> HeuristicEngine:
    return HeuristicEngine(
        {
            "Conv": {
                "math_trap": 0.35,
                "layout_trap": 0.30,
                "transcendental_trap": 0.15,
                "dead_code_trap": 0.15,
                "dynamic_shape_trap": 0.05,
            },
            "Gemm": {
                "math_trap": 0.25,
                "layout_trap": 0.20,
                "transcendental_trap": 0.20,
                "dead_code_trap": 0.25,
                "dynamic_shape_trap": 0.10,
            },
            "MatMul": {
                "math_trap": 0.20,
                "layout_trap": 0.20,
                "transcendental_trap": 0.20,
                "dead_code_trap": 0.30,
                "dynamic_shape_trap": 0.10,
            },
            "Add": {
                "math_trap": 0.25,
                "layout_trap": 0.25,
                "transcendental_trap": 0.20,
                "dead_code_trap": 0.15,
                "dynamic_shape_trap": 0.15,
            },
            "Relu": {
                "math_trap": 0.20,
                "layout_trap": 0.35,
                "transcendental_trap": 0.15,
                "dead_code_trap": 0.10,
                "dynamic_shape_trap": 0.20,
            },
        }
    )


def _required_feed_names(model) -> list[str]:
    init_names = {initializer.name for initializer in model.graph.initializer}
    return [inp.name for inp in model.graph.input if inp.name not in init_names]


def _load_seed_feeds(model, seed_bytes: bytes) -> dict[str, np.ndarray]:
    required_names = _required_feed_names(model)
    with np.load(io.BytesIO(seed_bytes), allow_pickle=False) as data:
        missing = [name for name in required_names if name not in data.files]
        if missing:
            raise ValueError(
                "Seed .npz is missing required model inputs: "
                + ", ".join(sorted(missing))
            )
        return {name: np.asarray(data[name]) for name in required_names}


def _json_number(value: float) -> float | str:
    """JSON has no NaN or Infinity, so send those as text the browser can read."""
    value = float(value)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


async def _emit(websocket: WebSocket, packet_type: str, **payload: Any) -> None:
    msg = {"type": packet_type}
    msg.update(payload)
    await websocket.send_json(msg)


def _run_fuzz_job(
    job: dict[str, Any],
    emit: Callable[..., None],
    stop_event: threading.Event,
) -> None:
    total_sessions = job["num_sessions"] if job["campaign_mode"] else 1
    all_discovered_bugs: list[dict[str, Any]] = []
    session_summaries: list[dict[str, Any]] = []
    global_iteration = 0
    tmp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
            tmp.write(job["model_bytes"])
            tmp_path = Path(tmp.name)

        emit(
            "log",
            message=(
                f"Loaded model: {job['model_filename']}, provider={job['execution_provider']}, "
                f"depth={job['mutation_depth']}, tau={job['tolerance_tau']:.1e}, "
                f"sessions={total_sessions}"
            ),
        )
        if job["seed_bytes"] is not None:
            emit("log", message=f"Loaded seed inputs: {job['seed_filename'] or 'seed.npz'}")
        else:
            emit("log", message="Using auto-generated dummy feeds.")

        for session_id in range(1, total_sessions + 1):
            if stop_event.is_set():
                break
            emit("log", message=f"=== Session {session_id}/{total_sessions} started ===")
            ingestor = ONNXIngestor()
            mutator = GuidedMutator(engine=_default_heuristic_engine(), depth=1)
            backend = ORTBackend()
            executor = PipelineExecutor(backend, provider=job["execution_provider"])
            oracle = DivergenceDetector()
            debugger = DeltaDebugger(ORTBackend(), oracle, provider=job["execution_provider"])

            base_model = ingestor.load_and_freeze(str(tmp_path))
            working_model = base_model
            session_bugs: list[dict[str, Any]] = []
            session_fail_signatures: list[str] = []
            session_iterations_executed = 0
            session_aborted_by_fatal = False

            try:
                if job["seed_bytes"] is not None:
                    feeds = _load_seed_feeds(base_model, job["seed_bytes"])
                else:
                    feeds = executor.build_feeds(base_model)
                baseline_outputs = executor.run_with_feeds(base_model, feeds)
            except Exception as exc:
                if _is_fatal_runtime_error(exc):
                    emit(
                        "log",
                        message=(
                            "CRITICAL: Compiler Runtime Crash detected! Logging and skipping session."
                        ),
                    )
                    fatal_bug = {
                        "session_id": session_id,
                        "node_name": "<runtime>",
                        "trap_type": "FATAL_COMPILER_ERROR",
                        "delta": "Infinity",
                    }
                    session_bugs.append(fatal_bug)
                    all_discovered_bugs.append(fatal_bug)
                    session_fail_signatures.append("FATAL_COMPILER_ERROR")
                    emit("bug_found", data=fatal_bug)
                    session_aborted_by_fatal = True
                else:
                    emit("log", message=f"Session initialization failed: {exc}")
                    session_aborted_by_fatal = True

            for iteration in range(1, job["mutation_depth"] + 1):
                if stop_event.is_set():
                    break
                if session_aborted_by_fatal:
                    break
                session_iterations_executed = iteration
                healthy_backup = copy.deepcopy(working_model)
                try:
                    candidate_model, iter_ledger = mutator.mutate(working_model)
                    mutated_outputs = executor.run_with_feeds(candidate_model, feeds)
                except InvalidMutantError:
                    emit("log", message=f"[S{session_id} iter {iteration}] skipped invalid mutant graph")
                    working_model = healthy_backup
                    continue
                except Exception as exc:
                    if _is_fatal_runtime_error(exc):
                        emit(
                            "log",
                            message=(
                                "CRITICAL: Compiler Runtime Crash detected! Logging and skipping session."
                            ),
                        )
                        fatal_bug = {
                            "session_id": session_id,
                            "node_name": "<runtime>",
                            "trap_type": "FATAL_COMPILER_ERROR",
                            "delta": "Infinity",
                        }
                        session_bugs.append(fatal_bug)
                        all_discovered_bugs.append(fatal_bug)
                        session_fail_signatures.append("FATAL_COMPILER_ERROR")
                        emit("bug_found", data=fatal_bug)
                        # Revert to stable state, abort current session, continue campaign.
                        working_model = copy.deepcopy(base_model)
                        session_aborted_by_fatal = True
                        break
                    emit(
                        "log",
                        message=(
                            f"[S{session_id} iter {iteration}] unexpected runtime error; "
                            f"skipping iteration. Details: {exc}"
                        ),
                    )
                    working_model = healthy_backup
                    continue

                try:
                    passed, delta = oracle.compare(
                        baseline_outputs,
                        mutated_outputs,
                        threshold=job["tolerance_tau"],
                    )
                except ValueError as exc:
                    emit(
                        "log",
                        message=(
                            f"[S{session_id} iter {iteration}] output signature corrupted; "
                            f"skipping. Details: {exc}"
                        ),
                    )
                    working_model = healthy_backup
                    continue

                global_iteration += 1
                emit(
                    "chart_update",
                    iteration=global_iteration,
                    delta=_json_number(delta),
                )

                applied = iter_ledger[-1] if iter_ledger else None
                if applied is not None:
                    emit(
                        "log",
                        message=(
                            f"[S{session_id} iter {iteration}] trap={applied.trap_applied} "
                            f"node={applied.node_name} op={applied.target_op_type} "
                            f"delta={delta:.6e} pass={passed}"
                        ),
                    )
                else:
                    emit(
                        "log",
                        message=f"[S{session_id} iter {iteration}] no-op mutation, delta={delta:.6e}",
                    )

                if not passed:
                    minimized: tuple[MutationRecord, ...] = tuple()
                    if iter_ledger:
                        try:
                            minimized = debugger.isolate_fault(
                                baseline_model=healthy_backup,
                                ledger=tuple(iter_ledger),
                                inputs=feeds,
                                threshold=job["tolerance_tau"],
                            )
                        except Exception as exc:
                            # Shrinking failed, so keep the full ledger as the answer.
                            emit("log", message=f"Delta debugging failed: {exc}")
                            minimized = tuple(iter_ledger)

                    if len(minimized) >= 1:
                        root = minimized[-1]
                        bug = {
                            "session_id": session_id,
                            "node_name": root.node_name,
                            "trap_type": root.trap_applied,
                            "delta": _json_number(delta),
                        }
                    else:
                        bug = {
                            "session_id": session_id,
                            "node_name": "<unknown>",
                            "trap_type": "<unknown>",
                            "delta": _json_number(delta),
                        }
                    session_bugs.append(bug)
                    all_discovered_bugs.append(bug)
                    session_fail_signatures.append(f"{bug['node_name']}:{bug['trap_type']}")

                    emit("bug_found", data=bug)
                    working_model = healthy_backup
                    continue

                # Keep the mutant, but always compare against the original model's
                # outputs. Every mutant should match the original, so small errors
                # must not be allowed to add up step by step.
                working_model = candidate_model

            session_summary = {
                "Session ID": session_id,
                "Total Iterations Executed": session_iterations_executed,
                "Number of Bugs Found": len(session_bugs),
                "Failing Nodes/Traps": session_fail_signatures,
            }
            session_summaries.append(session_summary)
            emit(
                "log",
                message=(
                    f"=== Session {session_id} complete: "
                    f"iterations={session_iterations_executed}, bugs={len(session_bugs)} ==="
                ),
            )

        total_bugs_found = int(
            sum(int(row["Number of Bugs Found"]) for row in session_summaries)
        )
        passing_sessions = int(
            sum(1 for row in session_summaries if int(row["Number of Bugs Found"]) == 0)
        )
        pass_rate = (passing_sessions / total_sessions) * 100.0 if total_sessions > 0 else 0.0

        emit(
            "summary",
            data={
                "total_sessions": total_sessions,
                "bugs_found": total_bugs_found,
                "pass_rate": pass_rate,
                "session_summaries": session_summaries,
                "bugs": all_discovered_bugs,
            },
        )
    except Exception as exc:
        emit("log", message=f"Fatal error: {exc}")
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
        emit("done")


@app.post("/api/fuzz")
async def create_fuzz_job(
    model_file: UploadFile = File(...),
    seed_file: UploadFile | None = File(default=None),
    campaign_mode: bool = Form(default=False),
    num_sessions: int = Form(default=5),
    execution_provider: str = Form(default="CPUExecutionProvider"),
    mutation_depth: int = Form(default=50),
    tolerance_tau: float = Form(default=1e-4),
):
    if mutation_depth < 1 or mutation_depth > 100:
        raise HTTPException(status_code=400, detail="mutation_depth must be in [1, 100]")
    if num_sessions < 1 or num_sessions > 100:
        raise HTTPException(status_code=400, detail="num_sessions must be in [1, 100]")

    model_bytes = await model_file.read()
    if not model_bytes:
        raise HTTPException(status_code=400, detail="Uploaded ONNX model is empty.")
    seed_bytes = await seed_file.read() if seed_file is not None else None

    job_id = uuid.uuid4().hex
    _jobs[job_id] = {
        "model_bytes": model_bytes,
        "seed_bytes": seed_bytes,
        "campaign_mode": bool(campaign_mode),
        "num_sessions": int(num_sessions),
        "execution_provider": execution_provider,
        "mutation_depth": int(mutation_depth),
        "tolerance_tau": float(tolerance_tau),
        "model_filename": model_file.filename or "uploaded.onnx",
        "seed_filename": seed_file.filename if seed_file is not None else None,
    }
    return JSONResponse(
        {
            "job_id": job_id,
            "ws_path": f"/api/ws/fuzz/{job_id}",
            "message": "Job created. Connect websocket to start streaming fuzz events.",
        }
    )


@app.websocket("/api/ws/fuzz/{job_id}")
async def fuzz_stream(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    job = _jobs.get(job_id)
    if job is None:
        await _emit(websocket, "log", message=f"Unknown job_id: {job_id}")
        await websocket.close(code=1008)
        return

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    stop_event = threading.Event()
    loop = asyncio.get_running_loop()

    def emit_from_thread(packet_type: str, **payload: Any) -> None:
        message = {"type": packet_type}
        message.update(payload)
        loop.call_soon_threadsafe(queue.put_nowait, message)

    worker = threading.Thread(
        target=_run_fuzz_job,
        args=(job, emit_from_thread, stop_event),
        daemon=True,
    )
    worker.start()
    try:
        while True:
            message = await queue.get()
            msg_type = message.get("type")
            if msg_type == "done":
                break
            await websocket.send_json(message)
    except Exception:
        stop_event.set()
    finally:
        _jobs.pop(job_id, None)
        stop_event.set()
        worker.join(timeout=1.0)
        await websocket.close()

