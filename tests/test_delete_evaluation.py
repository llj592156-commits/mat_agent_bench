from pathlib import Path

from fastapi.testclient import TestClient

from mat_bench.registry.registry import Registry
from mat_bench.schemas import EvalRunRecord
from mat_bench.server.store import SessionStore
from mat_bench.ui.app import create_app


def test_delete_requires_ownership_and_updates_all_result_views(tmp_path):
    registry = Registry(Path(__file__).resolve().parents[1] / "question_bank")
    question_id = registry.list_question_ids()[0]
    app = create_app(registry=registry, store_dir=tmp_path)
    store = SessionStore(tmp_path / "sessions.db")

    with TestClient(app) as owner, TestClient(app) as other:
        for client, username in ((owner, "owner"), (other, "other")):
            credentials = {"username": username, "password": "test-password"}
            assert client.post("/api/auth/register", json=credentials).status_code == 200
            assert client.post("/api/auth/login", json=credentials).status_code == 200

        token = owner.post("/api/tokens", json={"agent_name": "Test agent"}).json()["token"]
        headers = {"X-API-Token": token}
        session_id = owner.post(
            "/bench/sessions", headers=headers, json={"model_name": "test"},
        ).json()["session_id"]
        legacy_key = f"{token}:{session_id}:{question_id}"
        record = EvalRunRecord(
            question_id=question_id, mode="direct", repeat_idx=0,
            prompt="prompt", answer="answer", run_status="completed",
            overall_weighted_score=0.75,
        )
        results_url = f"/api/sessions/{session_id}/results"
        store.save_result(legacy_key, token, session_id, record.model_dump_json())
        stale_id = owner.get(results_url).json()[0]["id"]

        store.save_result(f"run:second:{question_id}", token, session_id, record.model_dump_json())
        replacement = record.model_copy(update={"overall_weighted_score": 0.5})
        store.save_result(legacy_key, token, session_id, replacement.model_dump_json())
        results = owner.get(results_url).json()
        new_id = next(row["id"] for row in results if row["score"] == 0.5)
        delete_url = f"{results_url}/{new_id}"

        assert token not in new_id
        assert other.get(results_url).json() == []
        assert other.delete(delete_url).status_code == 404
        assert owner.delete(f"{results_url}/{stale_id}").status_code == 404
        with TestClient(app) as anonymous:
            assert anonymous.delete(delete_url).status_code == 401

        question_url = f"/bench/results/{question_id}?session_id={session_id}"
        assert owner.get(question_url, headers=headers).json()[0]["overall_weighted_score"] == 0.5
        assert owner.get("/api/leaderboard").json()["total_evaluations"] == 2
        assert owner.delete(delete_url).status_code == 204
        assert owner.delete(delete_url).status_code == 404

        assert owner.get(question_url, headers=headers).status_code == 404
        assert owner.get("/bench/results", headers=headers).json()["total"] == 1
        assert owner.get("/api/leaderboard").json()["total_evaluations"] == 1
        assert owner.get("/api/sessions").json()[0]["eval_count"] == 1
        assert [row["score"] for row in owner.get(results_url).json()] == [0.75]
        assert legacy_key in SessionStore(tmp_path / "sessions.db").submission_result_keys()
