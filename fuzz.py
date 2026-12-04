"""Run FuzzDL from the command line, without the dashboard.

Examples:
    python fuzz.py examples/sample_model.onnx
    python fuzz.py model.onnx --sessions 5 --depth 100 --seed 42 --report bugs.csv

Exit code is 0 when no bugs are found and 1 when at least one is found,
so it can be used as a check in CI.
"""

import argparse
import csv
import sys
import threading
from pathlib import Path

from server import _run_fuzz_job


def parse_args():
    parser = argparse.ArgumentParser(description="Metamorphic fuzzing of an ONNX model.")
    parser.add_argument("model", help="path to the .onnx model")
    parser.add_argument("--inputs", help="optional .npz file with one array per model input")
    parser.add_argument("--sessions", type=int, default=1, help="number of sessions (default 1)")
    parser.add_argument("--depth", type=int, default=50, help="mutations per session (default 50)")
    parser.add_argument("--tau", type=float, default=1e-4, help="allowed difference (default 1e-4)")
    parser.add_argument("--provider", default="CPUExecutionProvider", help="ONNX Runtime provider")
    parser.add_argument("--seed", type=int, help="random seed, to repeat a run exactly")
    parser.add_argument("--report", help="save found bugs to this CSV file")
    parser.add_argument("--quiet", action="store_true", help="only print the summary")
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model)

    job = {
        "model_bytes": model_path.read_bytes(),
        "seed_bytes": Path(args.inputs).read_bytes() if args.inputs else None,
        "campaign_mode": args.sessions > 1,
        "num_sessions": args.sessions,
        "execution_provider": args.provider,
        "mutation_depth": args.depth,
        "tolerance_tau": args.tau,
        "random_seed": args.seed,
        "model_filename": model_path.name,
        "seed_filename": Path(args.inputs).name if args.inputs else None,
    }

    bugs = []
    summary = {}

    # The job loop sends events. Here we print them instead of using a WebSocket.
    def emit(kind, **payload):
        if kind == "log" and not args.quiet:
            print(payload["message"])
        elif kind == "bug_found":
            bugs.append(payload["data"])
            print(f"BUG: {payload['data']}")
        elif kind == "summary":
            summary.update(payload["data"])

    _run_fuzz_job(job, emit, threading.Event())

    if not summary:
        print("The run did not finish. See the log above.")
        return 2

    print()
    print(f"Sessions:  {summary['total_sessions']}")
    print(f"Bugs:      {summary['bugs_found']}")
    print(f"Pass rate: {summary['pass_rate']:.1f}% of sessions had no bugs")

    if args.report:
        with open(args.report, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["session_id", "node_name", "trap_type", "delta"])
            writer.writeheader()
            writer.writerows(bugs)
        print(f"Report:    {args.report}")

    if bugs:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
