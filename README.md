# FuzzDL — Metamorphic Fuzzing for Deep Learning Compiler Validation

An automated robustness testing framework for deep learning compilers, performing metamorphic testing over ONNX computational graphs to expose correctness regressions, layout-sensitive behavior, and numerical stability traps introduced by compiler optimization passes.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?logo=fastapi&logoColor=white) ![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=white) ![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED) ![License](https://img.shields.io/badge/License-MIT-green)

## Table of Contents

1. [Overview](#overview)
2. [System Architecture](#system-architecture)
3. [The Five-Phase Pipeline](#the-five-phase-pipeline)
4. [Features](#features)
5. [Tech Stack](#tech-stack)
6. [Project Structure](#project-structure)
7. [Installation](#installation)
8. [Running the System](#running-the-system)
9. [API Reference](#api-reference)
10. [Usage Guide](#usage-guide)
11. [Limitations](#limitations)
12. [Future Work](#future-work)

## Overview

FuzzDL applies metamorphic testing to ONNX models: it mutates a model's computational graph in structured, semantics-preserving ways, executes both the original and mutated graphs via ONNX Runtime, and flags cases where outputs diverge beyond a configurable numerical tolerance — surfacing bugs in compiler optimization passes that a simple correctness test would miss.

A single command (`run.py`) launches both the backend and a real-time web dashboard for configuring runs, watching live telemetry, and triaging discovered bugs.

## System Architecture

```text
┌──────────────────────────────────────────────────────────┐
│              React + Vite Frontend (port 5173)            │
│  SidebarControls │ MetricCard │ TelemetryPlaceholder       │
│  BugsTable │ LogsConsole                                   │
└───────────────────────────┬────────────────────────────────┘
                            │ POST /api/fuzz (multipart upload)
                            │ WS /api/ws/fuzz/{job_id}
                            ▼
┌──────────────────────────────────────────────────────────┐
│           FastAPI Backend — server.py (port 8080)         │
│                                                              │
│  Phase 1   ingestor.py        Load + validate ONNX graph   │
│  Phase 2   transformations.py Guided mutation (heuristic    │
│                                engine + trap visitors)      │
│  Phase 3   executor.py        Execute via ONNX Runtime      │
│  Phase 4   detector.py        Numerical oracle (NumPy)      │
│  Phase 5   delta_debugger.py  Bisect mutation ledger to     │
│                                isolate minimal failing case  │
└──────────────────────────────────────────────────────────┘
```

## The Five-Phase Pipeline

1. **Ingestion** (`ingestor.py`) — loads an ONNX model from disk/upload and validates it against the ONNX schema.
2. **Guided Mutation** (`transformations.py`) — applies graph mutations via a weighted heuristic engine, using "trap visitors" designed to target layout-sensitive and numerically unstable operations.
3. **Execution** (`executor.py`) — runs both the original and mutated graphs through ONNX Runtime with resolved shapes and generated dummy input feeds.
4. **Divergence Detection** (`detector.py`) — a strict numerical oracle compares outputs between original and mutated runs against a configurable tolerance (`tolerance_tau`).
5. **Delta Debugging** (`delta_debugger.py`) — when a divergence is found, bisects the mutation ledger to isolate the minimal set of mutations that reproduce the failure.

## Features

- Automated metamorphic testing over ONNX computational graphs
- Guided mutation engine with weighted heuristics, not purely random fuzzing
- Real-time telemetry dashboard (live chart of divergence delta per iteration, via WebSocket)
- Interactive bug triage table with streaming execution logs
- Delta debugging to isolate minimal failure-reproducing mutations
- Configurable mutation depth, numerical tolerance, execution provider, and multi-session campaign mode
- CSV report export for discovered traps/anomalies

## Tech Stack

**Backend:** Python 3.10+, FastAPI, ONNX, ONNX Runtime, NumPy
**Frontend:** React 18, Vite, TypeScript, Tailwind CSS, Recharts
**Transport:** Native FastAPI WebSockets for real-time job streaming

## Project Structure

```text
cdproject/
├── run.py                  # Single-command launcher: spawns uvicorn + npm dev together
├── server.py                # FastAPI app, job management, WebSocket streaming
├── backend/
│   ├── ingestor.py          # Phase 1: ONNX loading + schema validation
│   ├── transformations.py   # Phase 2: guided mutation engine
│   ├── executor.py          # Phase 3: ONNX Runtime execution
│   ├── detector.py          # Phase 4: numerical divergence oracle
│   ├── delta_debugger.py    # Phase 5: bisecting mutation ledgers
│   └── models.py            # Shared immutable pipeline records
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── SidebarControls.tsx
│   │   │   ├── MetricCard.tsx
│   │   │   ├── TelemetryPlaceholder.tsx   # Live divergence chart (Recharts)
│   │   │   ├── BugsTable.tsx
│   │   │   └── LogsConsole.tsx
│   │   ├── App.tsx
│   │   └── main.tsx
│   └── package.json
├── requirements.txt
└── README.md
```

## Installation

**Prerequisites:** Python 3.10+, Node.js 18+, npm.

```bash
git clone https://github.com/ishwariwakchaure5/FuzzDL-Metamorphic-Fuzzing-for-Deep-Learning-Compiler-Validation-.git
cd FuzzDL-Metamorphic-Fuzzing-for-Deep-Learning-Compiler-Validation-

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cd frontend
npm install
cd ..
```

## Running the System

**One command, both servers:**
```bash
python run.py
```
This starts the FastAPI backend (`uvicorn server:app`, port 8080) and the Vite frontend (port 5173) together, with colorized combined logs in one terminal.

**Or run them separately:**
```bash
# Terminal 1
uvicorn server:app --host 0.0.0.0 --port 8080 --reload

# Terminal 2
cd frontend && npm run dev
```

## API Reference

**`POST /api/fuzz`** — create a fuzzing job (multipart form)

| Field | Type | Default | Description |
|---|---|---|---|
| `model_file` | file | required | ONNX model to test |
| `seed_file` | file | optional | `.npz` seed inputs |
| `campaign_mode` | bool | `false` | Run multiple sessions |
| `num_sessions` | int | `5` | Sessions if campaign mode is on (1–100) |
| `execution_provider` | string | `CPUExecutionProvider` | ONNX Runtime execution provider |
| `mutation_depth` | int | `50` | Mutation iterations (1–100) |
| `tolerance_tau` | float | `1e-4` | Numerical divergence threshold |

Response:
```json
{
  "job_id": "a1b2c3...",
  "ws_path": "/api/ws/fuzz/a1b2c3...",
  "message": "Job created. Connect websocket to start streaming fuzz events."
}
```

**`WS /api/ws/fuzz/{job_id}`** — connect after job creation to receive real-time streamed events: telemetry points, log lines, and discovered bugs, until the run completes.

## Usage Guide

1. Run `python run.py` and open the printed Vite URL (typically `http://localhost:5173`).
2. Upload a target `.onnx` model, optionally with a `.npz` seed input file.
3. Configure mutation depth, tolerance, execution provider, and campaign settings in the sidebar.
4. Launch the run and watch live telemetry, streaming logs, and the bugs table populate in real time.
5. Export the CSV report of discovered traps for further analysis or CI integration.

## Limitations

- No automated test suite yet covering the mutation engine or divergence detector.
- Single-machine execution only — no distributed fuzzing across multiple workers.
- `tolerance_tau` is currently a single global threshold rather than being adaptive per-operator.

## Future Work

- Add a pytest suite covering each pipeline phase independently
- Support GPU execution providers for larger models
- Publish a benchmark comparing trap-detection rate across different ONNX Runtime optimization levels
