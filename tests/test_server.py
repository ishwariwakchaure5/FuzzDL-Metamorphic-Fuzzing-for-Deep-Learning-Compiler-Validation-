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
