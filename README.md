# FuzzDL: Metamorphic Fuzzing for Deep Learning Compiler Validation

[![Tests](https://github.com/ishwariwakchaure5/FuzzDL-Metamorphic-Fuzzing-for-Deep-Learning-Compiler-Validation-/actions/workflows/tests.yml/badge.svg)](https://github.com/ishwariwakchaure5/FuzzDL-Metamorphic-Fuzzing-for-Deep-Learning-Compiler-Validation-/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime-005CED)
![License](https://img.shields.io/badge/License-MIT-green)

FuzzDL tests a deep learning compiler (here, ONNX Runtime and its graph optimizer) without needing to know the "right answer" for any model.

It takes an ONNX model, rewrites its graph in ways that **should not change the result** (for example, adding `sin²(x) + cos²(x) − 1` to a tensor, which is always zero), runs the original and the rewritten model on the same inputs, and flags any case where the outputs differ by more than a tolerance `τ`. If they differ, either the compiler mishandled the rewritten graph or the rewrite exposed a numerical weakness. Both are worth knowing.

This idea is called **metamorphic testing**: you can't check one output against a known answer, but you can check that two runs which must agree really do agree.

![FuzzDL dashboard after a 3-session run](docs/dashboard.png)

**Highlights**

- 5 semantics-preserving graph traps, picked per operator by a weighted heuristic engine
- Every mutant is checked against the original model, with a configurable tolerance `τ`
- Delta debugging shrinks a failing mutation list down to the cause
- Live dashboard (FastAPI + WebSocket + React) and a command-line runner for CI
- Repeatable runs with `--seed`, a pytest suite and GitHub Actions CI

## How it works

```text
            ┌─────────────┐   upload .onnx (+ optional .npz inputs)
            │  React UI   │ ─────────────────────────────────────────┐
            │  (Vite)     │ ◀──── live logs, chart, bugs (WebSocket) │
            └─────────────┘                                          ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ FastAPI server (server.py)                                               │
│                                                                          │
│ 1. Ingest     backend/ingestor.py        load + onnx.checker validation  │
│ 2. Mutate     backend/transformations.py pick a node, pick a trap,       │
│                                          splice it into the graph        │
│ 3. Execute    backend/executor.py        run original and mutant in ORT  │
│ 4. Compare    backend/detector.py        max |original − mutant| vs τ    │
│ 5. Shrink     backend/delta_debugger.py  find the smallest set of        │
│                                          mutations that still fails      │
└──────────────────────────────────────────────────────────────────────────┘
```

Each iteration adds one trap to the graph. If the mutant still matches the original, it is kept and the next trap is added on top, so the graph gets more complex over time. If it diverges, the mutation is reported as a bug and the graph is rolled back. Every mutant is always compared against the **original** model's outputs, so small errors cannot quietly add up.

### The traps

Each trap wraps one node's output `x` in a small subgraph that is mathematically equal to `x`. The heuristic engine chooses a trap based on the node's op type (Conv, Gemm, MatMul, Add and Relu have their own weights).

| Trap | What it inserts | What it stresses |
|---|---|---|
| `math_trap` | `x + (sin²(x) + cos²(x) − 1)` | elementwise fusion, folding of trig identities |
| `layout_trap` | `Reshape(Reshape(x, [-1]), Shape(x))` | layout and reshape elimination passes |
| `transcendental_trap` | `log(exp(x))` | Exp/Log simplification and float overflow handling |
| `dead_code_trap` | `x + 0 · cos(sin(sin(sin(x))))` | dead code elimination, multiply-by-zero folding |
| `dynamic_shape_trap` | `x + (Size(NonZero([1])) − 1)` | shape ops whose value is only known at run time |

The trap is placed right after the node it wraps, and the original tensor name is kept, so the graph stays topologically sorted and the model's output names never change.

## Quick start

You need Python 3.10+ and Node.js 18+.

```bash
git clone https://github.com/ishwariwakchaure5/FuzzDL-Metamorphic-Fuzzing-for-Deep-Learning-Compiler-Validation-.git fuzzdl
cd fuzzdl

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cd frontend && npm install && cd ..
```

Make a small model to test with (Conv → Relu → Flatten → Gemm → Add):

```bash
python examples/make_sample_model.py
```

Start the backend and the dashboard together:

```bash
python run.py
```

Open http://localhost:5173, upload `examples/sample_model.onnx`, and press launch.

You can also run the two parts on their own:

```bash
uvicorn server:app --port 8080 --reload
```

```bash
cd frontend && npm run dev
```

The dashboard talks to `http://localhost:8080` by default. Set `VITE_API_BASE_URL` to point it somewhere else.

### Command line (no dashboard)

```bash
python fuzz.py examples/sample_model.onnx --sessions 5 --depth 50 --seed 42 --report bugs.csv
```

| Option | Default | Meaning |
|---|---|---|
| `--sessions` | `1` | Number of independent sessions |
| `--depth` | `50` | Mutation iterations per session |
| `--tau` | `1e-4` | Largest allowed absolute difference |
| `--seed` | random | Same seed gives the same mutations and inputs |
| `--inputs` | none | `.npz` file with one array per model input |
| `--provider` | `CPUExecutionProvider` | ONNX Runtime provider |
| `--report` | none | Save found bugs to a CSV file |

It exits with code `1` if any bug is found, so it can be used as a check in CI.

## Results on the sample model

| Run | Iterations | Reported |
|---|---|---|
| `--sessions 40 --depth 50 --seed 1` (τ = 1e-4) | 2,000 | 0 bugs, 100% of sessions pass |
| 40 seeds × 50 iterations, before the `Exp` fix below | 2,000 | a false NaN alarm |
| `--sessions 3 --depth 50 --tau 1e-9` | 150 | 18 to 20 "bugs", all float rounding of about 1e-7 |

The largest difference seen at τ = 1e-4 was about 5e-7, which is normal float32 rounding. ONNX Runtime on CPU handled every trap correctly, which is expected for a mature compiler.

The most useful finding was in the fuzzer itself. An early run reported NaN. Re-running the failing mutant with all ONNX Runtime optimizations turned off still gave NaN, so the compiler was not at fault. The cause was the `log(exp(x))` trap being stacked on another trap's `Exp` node, which gives `exp(exp(x))` and overflows float32. That trap now skips `Exp` nodes, and the false alarms went away.

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests check that:

- every trap, on several kinds of node in the sample model, gives a valid ONNX graph with the same outputs as before,
- the detector passes equal outputs and fails on large differences and NaNs,
- the delta debugger picks out the one bad mutation from a longer list (using a fake "buggy compiler"),
- a full job runs end to end through the HTTP + WebSocket API.

## API

**`POST /api/fuzz`** creates a job (multipart form).

| Field | Type | Default | Meaning |
|---|---|---|---|
| `model_file` | file | required | ONNX model to test |
| `seed_file` | file | none | `.npz` file with one array per model input. If missing, random inputs are generated. |
| `campaign_mode` | bool | `false` | Run several independent sessions |
| `num_sessions` | int | `5` | Number of sessions when campaign mode is on (1 to 100) |
| `execution_provider` | string | `CPUExecutionProvider` | ONNX Runtime provider (CPU is always kept as a fallback) |
| `mutation_depth` | int | `50` | Number of mutation iterations per session (1 to 100) |
| `tolerance_tau` | float | `1e-4` | Largest allowed absolute difference between outputs |
| `random_seed` | int | none | Set it to repeat a run exactly |

It returns a `job_id` and a `ws_path`.

**`WS /api/ws/fuzz/{job_id}`** starts the job and streams JSON messages:

| `type` | Contents |
|---|---|
| `log` | `message`: one line of the run log |
| `chart_update` | `iteration`, `delta`: one point for the live chart |
| `bug_found` | `data`: `session_id`, `node_name`, `trap_type`, `delta` |
| `summary` | `data`: totals, pass rate, per-session summaries, all bugs |

The socket closes when the job is done.

## Project layout

```text
fuzzdl/
├── run.py                    # starts backend + frontend in one terminal
├── fuzz.py                   # command-line runner (no dashboard)
├── server.py                 # FastAPI app, job loop, WebSocket streaming
├── backend/
│   ├── ingestor.py           # load and validate ONNX
│   ├── transformations.py    # heuristic engine + the five traps
│   ├── executor.py           # ONNX Runtime backend, input generation
│   ├── detector.py           # output comparison (the oracle)
│   ├── delta_debugger.py     # shrink a failing mutation list
│   └── models.py             # MutationRecord
├── examples/
│   └── make_sample_model.py  # builds a small test model
├── tests/                    # pytest suite
├── docs/                     # screenshot for this README
├── frontend/                 # React + Vite + Tailwind + Recharts dashboard
├── requirements.txt
└── requirements-dev.txt
```

## Reading the results

A reported bug means the mutant's output moved more than `τ` away from the original. Some things to keep in mind:

- `transcendental_trap` can fail for honest float reasons: `exp(x)` overflows float32 when `x` is above about 88, so `log(exp(x))` becomes `inf`. That is a numerical stability finding, not necessarily a compiler bug. To avoid the most common false alarm, this trap never wraps an `Exp` node (that would give `exp(exp(x))`, which overflows for `x` above about 4.5).
- To tell a compiler bug from a float limit, run the failing mutant again with ONNX Runtime's graph optimizations turned off. If it still fails, the compiler is not to blame.
- NaN and Infinity results are sent to the dashboard as the strings `"NaN"` and `"Infinity"`, because JSON cannot hold them as numbers.
- `math_trap` adds a rounding error of about `1e-7` per element. Setting `τ` far below that will report false positives.
- A `FATAL_COMPILER_ERROR` row means ONNX Runtime crashed while loading or running a graph that passed validation. That is the strongest kind of finding.

## Limitations

- Only ONNX Runtime is wired in. Other compilers (TVM, TensorRT, OpenVINO) would need their own `CompilerBackend`.
- Each iteration adds one trap, so the delta debugger usually has a single mutation to work with. It becomes more useful when several traps are applied per iteration.
- Traps only target float32 tensors (except `layout_trap`, which works on any type).
- `τ` is one global threshold rather than a per-operator one.
- Jobs are kept in memory, on one machine.

## Ideas for later

- Compare optimization levels against each other (for example `ORT_DISABLE_ALL` vs `ORT_ENABLE_ALL`) as a second oracle.
- Add a TVM backend.
- Save each failing mutant to disk as a ready-to-share reproducer.

## License

MIT. See [LICENSE](LICENSE).
