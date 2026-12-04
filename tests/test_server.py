from fastapi.testclient import TestClient

from server import app


def test_full_fuzz_job_over_websocket(sample_model):
    client = TestClient(app)
    model_bytes = sample_model.SerializeToString()

    response = client.post(
        "/api/fuzz",
        files={"model_file": ("sample.onnx", model_bytes, "application/octet-stream")},
        data={"mutation_depth": "5", "tolerance_tau": "1e-4"},
    )
    assert response.status_code == 200
    ws_path = response.json()["ws_path"]

    packets = []
    with client.websocket_connect(ws_path) as ws:
        while True:
            try:
                packets.append(ws.receive_json())
            except Exception:
                break

    types = [p["type"] for p in packets]
    assert "chart_update" in types
    summary = [p for p in packets if p["type"] == "summary"]
    assert len(summary) == 1
    assert summary[0]["data"]["total_sessions"] == 1


def test_bad_depth_is_rejected():
    client = TestClient(app)
    response = client.post(
        "/api/fuzz",
        files={"model_file": ("m.onnx", b"x", "application/octet-stream")},
        data={"mutation_depth": "0"},
    )
    assert response.status_code == 400


def test_nan_results_are_sent_as_valid_json(sample_model, monkeypatch):
    # Pretend every mutant gives NaN. Browsers cannot parse a bare NaN in JSON.
    import json

    import server

    monkeypatch.setattr(
        server.DivergenceDetector, "compare", staticmethod(lambda *a, **k: (False, float("nan")))
    )
    client = TestClient(app)
    response = client.post(
        "/api/fuzz",
        files={"model_file": ("sample.onnx", sample_model.SerializeToString())},
        data={"mutation_depth": "3"},
    )

    def no_nan(text):
        raise ValueError(f"not valid JSON for a browser: {text}")

    raw_messages = []
    with client.websocket_connect(response.json()["ws_path"]) as ws:
        while True:
            try:
                raw_messages.append(ws.receive_text())
            except Exception:
                break

    packets = [json.loads(raw, parse_constant=no_nan) for raw in raw_messages]
    bugs = [p for p in packets if p["type"] == "bug_found"]
    assert len(bugs) >= 1
    assert bugs[0]["data"]["delta"] == "NaN"
    assert any(p["type"] == "summary" for p in packets)


def test_same_seed_gives_same_run(sample_model):
    # Two runs with the same seed must produce the same chart values.
    import threading

    from server import _run_fuzz_job

    def run_once():
        deltas = []

        def emit(kind, **payload):
            if kind == "chart_update":
                deltas.append(payload["delta"])

        job = {
            "model_bytes": sample_model.SerializeToString(),
            "seed_bytes": None,
            "campaign_mode": False,
            "num_sessions": 1,
            "execution_provider": "CPUExecutionProvider",
            "mutation_depth": 10,
            "tolerance_tau": 1e-4,
            "random_seed": 7,
            "model_filename": "sample.onnx",
            "seed_filename": None,
        }
        _run_fuzz_job(job, emit, threading.Event())
        return deltas

    assert run_once() == run_once()
