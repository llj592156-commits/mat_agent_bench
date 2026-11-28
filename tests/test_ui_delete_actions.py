import sqlite3
from concurrent.futures import Future
from contextlib import closing
from importlib import import_module
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from mat_bench.registry import Question, Registry
from mat_bench.schemas import EvalRunRecord, QuestionItem
from mat_bench.server.store import SessionStore
from mat_bench.ui.app import create_app

server_app = import_module("mat_bench.server.app")


@pytest.fixture
def hosted(tmp_path):
    bank = tmp_path / "question_bank"
    item = QuestionItem(
        id="example", task_type="simulation", capabilities=["workflow_orchestration"],
        domain="agnostic", intent="Run a simulation", human_prompt_seed="Run a simulation",
        scoring_checklist=[{"id": "result", "criterion": "Reports a result", "verify": "llm_binary_judge"}],
    )
    registry = Registry.from_questions(bank, [Question(item=item, question_dir=bank / item.id)])
    app = create_app(registry=registry, store_dir=tmp_path)
    with TestClient(app) as owner, TestClient(app) as other:
        for client, username in ((owner, "owner"), (other, "other")):
            credentials = {"username": username, "password": "test-password"}
            assert client.post("/api/auth/register", json=credentials).status_code == 200
            assert client.post("/api/auth/login", json=credentials).status_code == 200
        yield owner, other, tmp_path, item.id


def _token(client, name="Test agent"):
    response = client.post("/api/tokens", json={"agent_name": name})
    assert response.status_code == 200, response.text
    return response.json()["token"]


def _record(question_id):
    return EvalRunRecord(
        question_id=question_id, mode="direct", repeat_idx=0, prompt="prompt", answer="answer",
        run_status="completed", overall_weighted_score=0.75,
    )


def _session(client, path, question_id, token):
    headers = {"X-API-Token": token}
    response = client.post("/bench/sessions", headers=headers, json={"model_name": "test"})
    assert response.status_code == 200, response.text
    session_id = response.json()["session_id"]
    record = _record(question_id)
    key = f"{token}:{session_id}:{question_id}"
    store = SessionStore(path / "sessions.db")
    store.save_result(key, token, session_id, record.model_dump_json())
    return session_id, key


def _assert_scope_empty(path, session_id, run_id):
    with closing(sqlite3.connect(path / "sessions.db")) as conn:
        for table in ("sessions", "results", "runs", "task_starts", "attempts", "grading_jobs"):
            assert conn.execute(
                f"SELECT 1 FROM {table} WHERE session_id = ?", (session_id,),
            ).fetchone() is None, table
        assert conn.execute(
            "SELECT 1 FROM run_task_starts WHERE run_id = ?", (run_id,),
        ).fetchone() is None


def test_delete_session_cascades_and_discard_in_flight_grade(hosted, monkeypatch):
    owner, other, path, question_id = hosted
    token = _token(owner)
    headers = {"X-API-Token": token}
    session_id, key = _session(owner, path, question_id, token)
    keep_session, _ = _session(owner, path, question_id, token)
    result_url = f"/api/sessions/{session_id}/results"
    result_id = owner.get(result_url).json()[0]["id"]
    assert owner.delete(f"{result_url}/{result_id}").status_code == 204
    store = SessionStore(path / "sessions.db")
    assert key in store.submission_result_keys()

    assert owner.get(f"/bench/questions/{question_id}", params={"session_id": session_id}).is_success
    run_response = owner.post(
        "/bench/runs", params={"session_id": session_id}, headers=headers,
        json={"question_ids": [question_id]},
    )
    assert run_response.status_code == 201, run_response.text
    run_id = run_response.json()["run_id"]
    run_url = f"/bench/runs/{run_id}"
    assert owner.get(f"{run_url}/tasks/{question_id}", headers=headers).status_code == 200

    future = Future()
    monkeypatch.setattr(server_app, "_grading_executor", SimpleNamespace(submit=lambda _: future))
    response = owner.post(
        f"/bench/submit/{question_id}", params={"run_id": run_id},
        headers={**headers, "Idempotency-Key": "test"}, files={"meta": (None, "{}")},
    )
    assert response.is_success, response.text
    job_id = response.json()["job_id"]
    store.save_result(f"run:{run_id}:{question_id}", token, session_id, _record(question_id).model_dump_json())

    delete_url = f"/api/sessions/{session_id}"
    assert other.delete(delete_url).status_code == 404
    with TestClient(owner.app) as anonymous:
        assert anonymous.delete(delete_url).status_code == 401
    deleted = owner.delete(delete_url)
    assert deleted.status_code == 204 and not deleted.content
    assert owner.delete(delete_url).status_code == 404

    future.set_result(_record(question_id))
    _assert_scope_empty(path, session_id, run_id)
    assert key not in store.submission_result_keys()
    assert run_id not in server_app._runs
    assert not any(key[0] == session_id for key in server_app._task_starts)
    assert not any(key[0] == run_id for key in server_app._run_task_starts)
    assert f"run:{run_id}:{question_id}" not in server_app._grading_pending
    assert owner.get(run_url, headers=headers).status_code == 404
    assert owner.get(f"/bench/grading-jobs/{job_id}", headers=headers).status_code == 404
    assert [row["session_id"] for row in owner.get("/bench/sessions", headers=headers).json()] == [keep_session]
    assert [row["session_id"] for row in owner.get("/api/sessions").json()] == [keep_session]


@pytest.mark.parametrize("split_ui", [False, True])
def test_delete_token_revokes_access_and_cascades(hosted, split_ui):
    owner, other, path, question_id = hosted
    token = _token(owner)
    keep_token = _token(owner, "Keep agent")
    sessions = [_session(owner, path, question_id, token)[0] for _ in range(2)]
    keep_session, _ = _session(owner, path, question_id, keep_token)
    url = f"/api/tokens/{token}"
    assert other.delete(url).status_code == 404
    if split_ui:
        ui_app = create_app(question_bank_dir=path / "empty-bank", store_dir=path)
        with TestClient(ui_app, cookies=dict(owner.cookies)) as ui:
            deleted = ui.delete(url)
    else:
        deleted = owner.delete(url)
    assert deleted.status_code == 204 and not deleted.content
    assert owner.delete(url).status_code == 404
    assert owner.get("/bench/sessions", headers={"X-API-Token": token}).status_code == 401
    assert owner.post(
        "/bench/sessions", headers={"X-API-Token": token}, json={"model_name": "test"},
    ).status_code == 401
    assert [row["token"] for row in owner.get("/api/tokens").json()] == [keep_token]
    assert [row["session_id"] for row in owner.get("/api/sessions").json()] == [keep_session]

    for db, table in (("ui.db", "user_tokens"), ("tokens.db", "tokens")):
        with closing(sqlite3.connect(path / db)) as conn:
            assert conn.execute(f"SELECT token FROM {table}").fetchall() == [(keep_token,)]
    for session_id in sessions:
        _assert_scope_empty(path, session_id, "unused")


def test_delete_session_tolerates_legacy_dependent_tables(hosted):
    owner, _, path, question_id = hosted
    token = _token(owner)
    session_id, _ = _session(owner, path, question_id, token)
    with closing(sqlite3.connect(path / "sessions.db")) as conn, conn:
        conn.execute("DROP TABLE grading_jobs")
        conn.execute("DROP TABLE run_task_starts")
        conn.execute("CREATE TABLE run_task_starts (legacy_id TEXT PRIMARY KEY)")
    assert owner.delete(f"/api/sessions/{session_id}").status_code == 204
    assert owner.get("/api/sessions").json() == []


def test_token_delete_rolls_back_on_failed_cascade(hosted):
    owner, _, path, question_id = hosted
    token = _token(owner)
    session_id, _ = _session(owner, path, question_id, token)
    with closing(sqlite3.connect(path / "sessions.db")) as conn, conn:
        conn.execute(
            "CREATE TRIGGER reject_result_delete BEFORE DELETE ON results"
            " BEGIN SELECT RAISE(ABORT, 'blocked for test'); END"
        )
    with TestClient(owner.app, cookies=dict(owner.cookies), raise_server_exceptions=False) as client:
        assert client.delete(f"/api/tokens/{token}").status_code == 500
    assert [row["token"] for row in owner.get("/api/tokens").json()] == [token]
    assert owner.get("/bench/sessions", headers={"X-API-Token": token}).status_code == 200
    assert len(owner.get(f"/api/sessions/{session_id}/results").json()) == 1
