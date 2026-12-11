import math
import os

import pytest

import api
from evaluate import load_test_set
from inference import DEFAULT_MODEL_PATH


@pytest.fixture(scope="module")
def client():
    return api.create_app().test_client()


@pytest.fixture(scope="module")
def history(client):
    features = client.get("/api/health").get_json()["features"]
    df, true_rul = load_test_set("FD001")
    engine = df[df.unit == 31]  # 196 recorded cycles
    return [{f: float(row[f]) for f in features} for _, row in engine.iterrows()], true_rul[30]


def test_health_describes_the_model(client):
    body = client.get("/api/health").get_json()
    assert body["status"] == "ok"
    # raw columns: 3 operating settings + 14 sensors; model inputs: 14 normalized sensors + 6 condition codes
    assert len(body["features"]) == 17 and body["model"]["input_size"] == 20
    assert body["datasets"] == ["FD001", "FD002", "FD003", "FD004"] and body["normalization"] == "condition"
    assert body["sequence_length"] > 0 and body["n_parameters"] > 0


def test_predict_from_full_history(client, history):
    cycles, true_rul = history
    r = client.post("/api/predict", json={"cycles": cycles})
    assert r.status_code == 200
    body = r.get_json()
    assert body["cycles_used"] == client.get("/api/health").get_json()["sequence_length"]
    assert "warning" not in body
    assert body["status"] in {"critical", "warning", "healthy"}
    assert abs(body["rul"] - true_rul) < 30


def test_single_cycle_is_accepted_with_a_warning(client, history):
    cycles, _ = history
    r = client.post("/api/predict", json={"cycles": [cycles[-1]]})
    assert r.status_code == 200 and "warning" in r.get_json()


@pytest.mark.parametrize("body", [
    [1, 2, 3],
    {"sensor_2": 1.0},  # one cycle not wrapped in {"cycles": [...]}
    {"cycles": []},
    {"cycles": "abc"},
    {"cycles": [{"sensor_2": 1.0}]},
])
def test_bad_requests_get_400(client, body):
    r = client.post("/api/predict", json=body)
    assert r.status_code == 400 and r.get_json()["error"]


def test_non_json_body_gets_400(client):
    assert client.post("/api/predict", data="not json", content_type="text/plain").status_code == 400


def test_non_numeric_and_non_finite_values_get_400(client, history):
    cycles, _ = history
    assert client.post("/api/predict", json={"cycles": [dict(cycles[0], sensor_2="abc")]}).status_code == 400
    assert client.post("/api/predict", json={"cycles": [dict(cycles[0], sensor_2=None)]}).status_code == 400
    nan_body = '{"cycles": [{"sensor_2": NaN}]}'
    assert client.post("/api/predict", data=nan_body, content_type="application/json").status_code == 400
    assert client.post("/api/predict", json={"cycles": [dict(cycles[0], sensor_2=math.inf)]}).status_code == 400


def test_payload_size_is_limited(client, history):
    cycles, _ = history
    assert client.post("/api/predict", json={"cycles": cycles * 10}).status_code == 400


def test_fleet_engine_and_metrics_agree(client):
    fleet = client.get("/api/fleet").get_json()
    assert len(fleet["engines"]) == 100
    assert sum(fleet["counts"].values()) == 100

    e31 = next(e for e in fleet["engines"] if e["unit"] == 31)
    detail = client.get("/api/engines/31").get_json()
    assert len(detail["trajectory"]) == detail["n_cycles"] == e31["n_cycles"]
    # the last point of the trajectory is the fleet prediction
    assert round(detail["trajectory"][-1]["predicted_rul"]) == e31["predicted_rul"]
    assert detail["trajectory"][-1]["true_rul"] == e31["true_rul"]

    metrics = client.get("/api/metrics").get_json()
    assert sum(b["count"] for b in metrics["error_histogram"]) <= 100
    assert len(metrics["scatter"]) == 100
    assert metrics["official"]["n"] == 100


def test_unknown_engine_is_404(client):
    assert client.get("/api/engines/999").status_code == 404


@pytest.mark.parametrize("dataset, engines", [("FD002", 259), ("FD004", 248)])
def test_every_test_set_is_served(client, dataset, engines):
    fleet = client.get(f"/api/fleet?dataset={dataset}").get_json()
    assert fleet["dataset"] == dataset and len(fleet["engines"]) == engines
    detail = client.get(f"/api/engines/1?dataset={dataset}").get_json()
    assert detail["dataset"] == dataset and len(detail["trajectory"]) == detail["n_cycles"]
    assert detail["trajectory"][-1]["true_rul"] == fleet["engines"][0]["true_rul"]
    metrics = client.get(f"/api/metrics?dataset={dataset.lower()}").get_json()
    assert metrics["dataset"] == dataset and metrics["official"]["n"] == engines


def test_unknown_dataset_is_400(client):
    assert client.get("/api/fleet?dataset=FD005").status_code == 400
    assert client.get("/api/engines/1?dataset=abc").status_code == 400


def test_the_ensemble_serves_a_range_everywhere(client, history):
    health = client.get("/api/health").get_json()
    assert health["ensemble"]["networks"] >= 2
    for e in client.get("/api/fleet").get_json()["engines"]:
        assert 0 <= e["rul_low"] <= e["predicted_rul"]
        assert e["rul_high"] is None or e["rul_high"] >= e["predicted_rul"]
    detail = client.get("/api/engines/31").get_json()
    assert all("rul_low" in t and "rul_high" in t for t in detail["trajectory"])
    body = client.post("/api/predict", json={"cycles": history[0]}).get_json()
    assert body["rul_low"] <= body["rul"]
    rng = client.get("/api/metrics").get_json()["range"]
    assert rng["level"] == 0.8 and 0.65 <= rng["coverage"] <= 0.95


def test_a_single_checkpoint_serves_no_range():
    single = api.create_app(model_path=DEFAULT_MODEL_PATH).test_client()
    assert single.get("/api/health").get_json()["ensemble"] is None
    assert "rul_low" not in single.get("/api/fleet").get_json()["engines"][0]
    assert single.get("/api/metrics").get_json()["range"] is None


def test_csv_template_lists_exactly_the_columns_the_api_needs(client):
    with open(os.path.join(api.ROOT, "aircraft_telemetry_template.csv"), encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    assert header == client.get("/api/health").get_json()["features"]
