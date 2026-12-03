"""Integration tests for FastAPI endpoints and WebSocket telemetry stream."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_health_and_initial_state() -> None:
    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "ok"

        state_res = client.get("/api/state")
        assert state_res.status_code == 200
        payload = state_res.json()
        assert payload["domain"] == "cloud_microservices"
        assert payload["dag"]["is_dag"] is True
        assert len(payload["dag"]["nodes"]) == 7
        assert len(payload["telemetry_window"]) == 60
        assert payload["recommendation"]["primary_lever"] == "cache_hit_rate"
        assert payload["refutation"]["causal_confidence_score"] >= 70.0


def test_switch_domain_fault_lifecycle_and_what_if() -> None:
    with TestClient(app) as client:
        sw_res = client.post("/api/switch-domain", json={"domain": "nasa_turbofan"})
        assert sw_res.status_code == 200
        sw_data = sw_res.json()
        assert sw_data["domain"] == "nasa_turbofan"
        assert sw_data["root_lever"] == "coolant_flow"
        assert sw_data["decoy_var"] == "vibration_decoy"

        # Inject root-cause fault -> failure spikes > 0.75
        fault_res = client.post("/api/inject-fault", json={"fault_type": "root_cause"})
        assert fault_res.status_code == 200
        fault_data = fault_res.json()
        assert fault_data["mode"] == "root_cause_fault"
        assert fault_data["latest_telemetry"]["failure_probability"] > 0.75

        # What-if on root lever vs decoy
        wi_fix = client.post("/api/what-if", json={"interventions": {"coolant_flow": 90.0}})
        assert wi_fix.status_code == 200
        assert wi_fix.json()["counterfactual_failure_prob"] < 0.15

        wi_decoy = client.post("/api/what-if", json={"interventions": {"vibration_decoy": 98.0}})
        assert wi_decoy.status_code == 200
        assert abs(wi_decoy.json()["failure_prob_delta"]) < 0.03

        # Apply counterfactual fix -> failure drops < 0.15
        fix_res = client.post("/api/inject-fault", json={"fault_type": "apply_fix"})
        assert fix_res.status_code == 200
        assert fix_res.json()["mode"] == "fix_applied"
        assert fix_res.json()["latest_telemetry"]["failure_probability"] < 0.15

        # Decoy spike -> decoy > 92% while failure stays < 0.25
        decoy_res = client.post("/api/inject-fault", json={"fault_type": "decoy_spike"})
        assert decoy_res.status_code == 200
        decoy_data = decoy_res.json()
        assert decoy_data["latest_telemetry"]["vibration_decoy"] > 92.0
        assert decoy_data["latest_telemetry"]["failure_probability"] < 0.25

        # Reset -> back to baseline
        reset_res = client.post("/api/inject-fault", json={"fault_type": "reset"})
        assert reset_res.status_code == 200
        assert reset_res.json()["mode"] == "baseline"
        assert reset_res.json()["latest_telemetry"]["failure_probability"] < 0.15

        # Restore default domain
        client.post("/api/switch-domain", json={"domain": "cloud_microservices"})


def test_upload_csv_and_benchmark() -> None:
    csv_path = DATA_DIR / "sample_turbofan_telemetry.csv"
    with TestClient(app) as client:
        with csv_path.open("rb") as fh:
            up_res = client.post(
                "/api/upload-csv",
                files={"file": ("sample_turbofan_telemetry.csv", fh, "text/csv")},
            )
        assert up_res.status_code == 200
        up_data = up_res.json()
        assert up_data["domain"] == "custom_csv"
        assert up_data["dataset_source"] == "sample_turbofan_telemetry.csv"
        assert up_data["dag"]["is_dag"] is True
        assert len(up_data["sensitivity_analysis"]) == 6

        bad_res = client.post(
            "/api/upload-csv",
            files={"file": ("bad.csv", b"a,b\n1,2\n", "text/csv")},
        )
        assert bad_res.status_code == 400

        # Switch back to cloud_microservices and run 50-trial benchmark
        client.post("/api/switch-domain", json={"domain": "cloud_microservices"})
        bench_res = client.get("/api/benchmark")
        assert bench_res.status_code == 200
        bench = bench_res.json()
        assert bench["total_trials"] == 50
        assert bench["decoy_trials"] == 25
        assert bench["fault_trials"] == 25
        rf_stats = bench["baseline_rf_correlation"]
        ct_stats = bench["causaltwin"]
        assert ct_stats["false_root_cause_alarm_rate_pct"] < rf_stats["false_root_cause_alarm_rate_pct"]
        assert ct_stats["failure_prevention_success_rate_pct"] >= 80.0
        assert ct_stats["failure_prevention_success_rate_pct"] > rf_stats["failure_prevention_success_rate_pct"]


def test_websocket_telemetry_stream() -> None:
    with TestClient(app) as client:
        with client.websocket_connect("/ws/telemetry") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "telemetry_snapshot"
            start_tick = snap["tick"]

            tick_msg = ws.receive_json()
            assert tick_msg["type"] == "telemetry_tick"
            assert tick_msg["tick"] > start_tick
            assert "latest_telemetry" in tick_msg
            assert "dag" in tick_msg
