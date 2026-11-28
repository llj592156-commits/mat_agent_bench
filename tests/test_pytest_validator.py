import subprocess
import sys
from textwrap import dedent

import pytest

from mat_bench.evaluation.evaluator import BinaryEvaluator
from mat_bench.evaluation.evidence import EvidenceBundle
from mat_bench.evaluation.grade import grade_question
from mat_bench.registry import Registry
from mat_bench.schemas import TokenUsageRecord
from mat_bench.validators import pytest_runner, run_pytest_check


@pytest.fixture
def submission(tmp_path):
    workspace = tmp_path / 'workspace'
    question = tmp_path / 'question_bank' / 'pytest_example'
    (workspace / 'src').mkdir(parents=True)
    (workspace / 'results').mkdir()
    (question / 'tests').mkdir(parents=True)
    (workspace / 'src' / 'agent_solution.py').write_text('VALUE = 42\n', encoding='utf-8')
    (workspace / 'results' / 'scores.json').write_text('{"score": 42}', encoding='utf-8')
    (question / 'tests' / 'test_hidden.py').write_text(dedent('''\
        import json
        import os
        from pathlib import Path

        from agent_solution import VALUE

        def test_artifact():
            workspace = Path(os.environ['MAT_BENCH_WORKSPACE'])
            question = Path(os.environ['MAT_BENCH_QUESTION_DIR'])
            assert Path.cwd() == workspace
            assert Path(__file__).parent.parent == question
            assert json.loads((workspace / 'results' / 'scores.json').read_text()) == {'score': VALUE}

        def test_failure():
            assert False, 'the score is invalid'
        '''), encoding='utf-8')
    return workspace, question


def test_runs_selected_node_with_workspace_imports(submission, monkeypatch):
    monkeypatch.setenv('PYTEST_ADDOPTS', '--collect-only')
    passed, detail = run_pytest_check(*submission, {
        'script': 'tests/test_hidden.py', 'nodeid': 'test_artifact', 'args': ['-v'],
    })
    assert passed, detail


def test_reports_assertion_failure(submission):
    passed, detail = run_pytest_check(*submission, {'script': 'tests/test_hidden.py'})
    assert not passed
    assert 'the score is invalid' in detail
    assert len(detail) <= 500


@pytest.mark.parametrize(('configured_timeout', 'expected'), [(0.5, 5), (8.5, 8.5), (1000, 300)])
def test_reports_timeout(submission, monkeypatch, configured_timeout, expected):
    def expire(command, **kwargs):
        assert command[:3] == [sys.executable, '-m', 'pytest']
        assert kwargs['timeout'] == expected
        raise subprocess.TimeoutExpired(command, kwargs['timeout'])

    monkeypatch.setattr(pytest_runner.subprocess, 'run', expire)
    assert run_pytest_check(*submission, {
        'script': 'tests/test_hidden.py', 'timeout_sec': configured_timeout,
    }) == (False, f'pytest timed out after {expected:g}s')


def test_rejects_path_traversal(submission):
    workspace, question = submission
    (question.parent / 'outside.py').write_text('def test_outside(): pass\n', encoding='utf-8')
    passed, detail = run_pytest_check(workspace, question, {'script': '../outside.py'})
    assert not passed
    assert 'inside question_dir' in detail


def test_reports_missing_workspace_and_script(submission):
    workspace, question = submission
    config = {'script': 'missing.py'}
    assert run_pytest_check(workspace / 'missing', question, config) == (
        False, 'workspace directory does not exist',
    )
    assert run_pytest_check(workspace, question, config) == (
        False, 'pytest script does not exist: missing.py',
    )
    assert run_pytest_check(workspace, None, config) == (
        False, 'question_dir unavailable for pytest script resolution',
    )


def test_reports_missing_pytest(submission, monkeypatch):
    monkeypatch.setattr(pytest_runner.importlib.util, 'find_spec', lambda name: None)
    assert run_pytest_check(*submission, {'script': 'tests/test_hidden.py'}) == (
        False, 'pytest not installed in evaluator python environment',
    )


def test_rejects_collection_only_flag(submission):
    assert run_pytest_check(*submission, {
        'script': 'tests/test_hidden.py', 'args': ['--collect-only'],
    }) == (False, 'unsupported pytest args')


def test_runs_inline_code_and_cleans_up(submission):
    workspace, _ = submission
    before = set(workspace.iterdir())
    passed, detail = run_pytest_check(workspace, None, {
        'code': 'from agent_solution import VALUE\ndef test_inline(): assert VALUE == 42\n',
    })
    assert passed, detail
    assert set(workspace.iterdir()) == before


@pytest.fixture
def registered_submission(submission):
    workspace, question_dir = submission
    (question_dir / 'question.yaml').write_text(dedent('''\
        id: pytest_example
        task_type: simulation
        capabilities: [workflow_orchestration]
        domain: agnostic
        intent: Check a simulation output
        human_prompt_seed: Produce scores.json
        reference_answers:
          - key: output
            value:
              script: tests/test_hidden.py
              nodeid: test_artifact
        scoring_checklist:
          - id: output
            criterion: Output matches the computed score
            verify: pytest_check
        '''), encoding='utf-8')
    question = Registry(question_dir.parent).get_question('pytest_example')
    assert question.question_dir == question_dir.resolve()
    evidence = EvidenceBundle(task_id=question.id, workspace_dir=str(workspace))
    return question, evidence


def test_registry_evaluator_and_grade_question(registered_submission):
    question, evidence = registered_submission
    record = BinaryEvaluator().evaluate(question=question, answer='', evidence=evidence)
    assert record.criteria_results['output'].passed, record.criteria_results['output']
    report = grade_question(question=question, answer='', evidence=evidence)
    assert report.passed, report.detail


def test_hosted_grading_worker(registered_submission):
    pytest.importorskip('fastapi')
    from mat_bench.server.app import _do_grade

    question, evidence = registered_submission
    record = _do_grade(question, '', evidence, TokenUsageRecord(), 'completed', 'test', 0)
    assert record.criteria_results['output'].passed, record.criteria_results['output']
