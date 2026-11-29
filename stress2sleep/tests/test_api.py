import pytest
from fastapi.testclient import TestClient

from app import config, registry
from app.main import app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    registry.MODEL_PATH = d / "model.joblib"
    registry.REPORT_PATH = d / "report.json"
    return TestClient(app)


HISTORY = {"history": [
    {"date": "2024-03-01", "stress": 2, "se_last_night": 91},
    {"date": "2024-03-02", "stress": 3, "se_last_night": 90},
    {"date": "2024-03-03", "stress": 4, "se_last_night": 88},
]}


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_train_predict_whatif(client):
    r = client.post("/train", json={"source": "synthetic", "evaluate": False,
                                    "synthetic": {"n_participants": 6, "n_days": 60}})
    assert r.status_code == 200, r.text
    p = client.post("/predict", json=HISTORY)
    assert p.status_code == 200, p.text
    body = p.json()
    assert body["interval90"][0] <= body["predicted_se"] <= body["interval90"][1]
    w = client.post("/what-if", json=HISTORY).json()
    se = [c["predicted_se"] for c in w["curve"]]
    assert all(a >= b - 1e-9 for a, b in zip(se, se[1:])), "more stress must never raise predicted SE"
    assert client.get("/metrics").status_code == 200


def test_validation_rejects_bad_stress(client):
    bad = {"history": [{"date": "2024-03-01", "stress": 9}]}
    assert client.post("/predict", json=bad).status_code == 422


def test_synthetic_endpoint(client):
    r = client.post("/synthetic/generate", json={"n_participants": 3, "n_days": 30, "effect_scale": 0})
    assert r.status_code == 200
    assert r.json()["true_mean_gain_if_stress_minus1"] == 0.0


# ---------------------------------------------------------------- Task 5: new kinds, weighting fields, E6 endpoint
SMALL = {"n_participants": 5, "n_days": 60}


def test_train_request_accepts_new_kinds_and_weighting_fields(client):
    for kind in ["mixed_effects", "mixed_effects_anchored", "random_forest", "mlp"]:
        r = client.post("/train", json={"source": "synthetic", "evaluate": False, "kind": kind, "synthetic": SMALL})
        assert r.status_code == 200, (kind, r.text)
        assert r.json()["model"]["kind"] == kind
    r = client.post("/train", json={"source": "synthetic", "evaluate": False, "kind": "ridge", "synthetic": SMALL,
                                    "baseline_mode": "ewm", "sample_weighting": "poor_nights", "poor_weight": 2})
    assert r.status_code == 200, r.text
    m = r.json()["model"]
    assert (m["baseline_mode"], m["sample_weighting"], m["poor_weight"]) == ("ewm", "poor_nights", 2.0)
    assert client.get("/health").json()["model"]["baseline_mode"] == "ewm"
    assert client.post("/predict", json=HISTORY).status_code == 200            # the ewm model serves predictions
    r = client.post("/train", json={"source": "synthetic", "evaluate": False, "kind": "hgb_monotone",
                                    "synthetic": SMALL, "baseline_mode": "shrunk", "sample_weighting": "balanced"})
    assert r.status_code == 200, r.text


def test_train_request_rejects_bad_values(client):
    for bad in [{"kind": "xgboost"}, {"baseline_mode": "median"}, {"sample_weighting": "random"},
                {"sample_weighting": "poor_nights", "poor_weight": -1},
                {"kind": "mixed_effects", "sample_weighting": "balanced"},
                {"kind": "mixed_effects_anchored", "sample_weighting": "poor_nights"}]:
        r = client.post("/train", json={"source": "synthetic", "evaluate": False, "synthetic": SMALL, **bad})
        assert r.status_code == 422, (bad, r.text)


def test_metrics_report_includes_ensemble_weights_only_for_ensemble(client):
    r = client.post("/train", json={"source": "synthetic", "evaluate": False, "kind": "ensemble", "synthetic": SMALL})
    assert r.status_code == 200, r.text
    rep = client.get("/metrics").json()
    w = rep["ensemble_weights"]
    assert list(w) == ["ridge", "mixed_effects", "random_forest", "hgb_monotone", "mlp"]
    assert all(v >= 0 for v in w.values()) and abs(sum(w.values()) - 1.0) < 1e-3
    assert rep["model"]["ensemble_weights"] == w and rep["model"]["kind"] == "ensemble"
    assert client.post("/predict", json=HISTORY).status_code == 200
    client.post("/train", json={"source": "synthetic", "evaluate": False, "kind": "ridge", "synthetic": SMALL})
    assert "ensemble_weights" not in client.get("/metrics").json()


def test_ensemble_with_evaluation_reports_cv_mean_weights(client):
    r = client.post("/train", json={"source": "synthetic", "kind": "ensemble",
                                    "synthetic": {"n_participants": 4, "n_days": 50}})
    assert r.status_code == 200, r.text
    rep = r.json()
    assert rep["participant_held_out"]["n_folds"] == 4                          # leave-one-participant-out
    assert abs(sum(rep["ensemble_weights_cv_mean"].values()) - 1.0) < 1e-3


def test_models_compare_404_until_e6_has_run(client, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    for source in ("synthetic", "pmdata"):
        r = client.get("/models/compare", params={"source": source})
        assert r.status_code == 404 and "--only E6" in r.json()["detail"]
    (tmp_path / "synthetic").mkdir()
    (tmp_path / "synthetic" / "E6_model_comparison.csv").write_text("model,mae_mean\nridge,2.2\n")
    assert client.get("/models/compare", params={"source": "synthetic"}).status_code == 404   # summary still missing


def test_models_compare_returns_table_and_verdict(client, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    d = tmp_path / "pmdata"
    d.mkdir()
    (d / "E6_model_comparison.csv").write_text("model,mae_mean,r2_mean\npersonal_baseline,2.171,0.257\nridge,2.191,\n")
    (d / "E6_summary.md").write_text("# E6\n\n## Verdict\n\nNo model is significantly better than "
                                     "personal_baseline; the simplest of the tied models is personal_baseline.\n")
    r = client.get("/models/compare", params={"source": "pmdata"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["source"] == "pmdata" and body["verdict"].startswith("No model is significantly better")
    assert body["comparison"][0] == {"model": "personal_baseline", "mae_mean": 2.171, "r2_mean": 0.257}
    assert body["comparison"][1]["r2_mean"] is None                              # NaN is returned as null
    assert "## Verdict" in body["summary_md"]
    assert client.get("/models/compare", params={"source": "mars"}).status_code == 422
