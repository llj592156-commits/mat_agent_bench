from unittest.mock import Mock

import pytest

from mat_bench.evaluation.checks import build_llm_context
from mat_bench.evaluation.evaluator import BinaryEvaluator
from mat_bench.evaluation.evidence import EvidenceBundle
from mat_bench.schemas import EvalRunRecord, QuestionItem
from mat_bench.validators import check_text_file_numeric_range


@pytest.mark.parametrize(('content', 'key', 'passes'), [
    ('{"relative_error": 0.50, "nested": {"relative_error": 0.01}}', 'relative_error', False),
    ('{"relative_error": 0.50, "nested": {"relative_error": 0.01}}', 'nested.relative_error', True),
    ('{"relative_error": null, "nested": {"relative_error": 0.01}}', 'relative_error', False),
    ('{"a": {"relative_error": 0.50}, "b": {"c": {"relative_error": 0.01}}}', 'relative_error', False),
    ('{"nested": {"relative_error": 0.01}}', 'relative_error', True),
    ('{"relative_error": 0.01}', 'relative_error', True),
    ('relative_error=0.01\n', 'relative_error', True),
    ('relative_error 0.01\n', 'relative_error', True),
    ('step,relative_error\n1,0.01\n', 'relative_error', True),
])
def test_numeric_key_lookup(tmp_path, content, key, passes):
    (tmp_path / 'results.txt').write_text(content, encoding='utf-8')
    passed, detail = check_text_file_numeric_range(
        tmp_path, filename='results.txt', checks=[{'key': key, 'max': 0.10}],
    )
    assert passed is passes, detail


@pytest.fixture
def question():
    return QuestionItem(
        id='rigor',
        task_type='simulation',
        capabilities=['workflow_orchestration'],
        domain='agnostic',
        intent='Review the simulation',
        human_prompt_seed='Run the simulation',
        scoring_checklist=[
            {'id': 'judge', 'criterion': 'Report the simulation results', 'verify': 'llm_binary_judge'},
            {'id': 'token', 'criterion': 'Mention simulation', 'verify': 'contains_all'},
        ],
        reference_answers=[{'key': 'token', 'value': ['simulation']}],
    )


@pytest.mark.parametrize('workers', [1, 2])
@pytest.mark.parametrize(('reply', 'judge_error', 'attempts', 'expected_reason'), [
    ('plain text', True, 3, 'LLM response contained no JSON object'),
    (ConnectionError('provider unreachable'), True, 3, 'LLM request failed (ConnectionError)'),
    ('{"passed": false, "reason": "Missing results"}', False, 1, 'Missing results'),
])
def test_judge_error_is_distinct_from_negative_verdict(
    question, workers, reply, judge_error, attempts, expected_reason,
):
    evaluator = BinaryEvaluator(parallel_checklist_workers=workers)
    chat = Mock(side_effect=reply) if isinstance(reply, Exception) else Mock(return_value=reply)
    evaluator._llm = Mock(chat=chat)
    record = evaluator.evaluate(question=question, answer='simulation')
    result = record.criteria_results['judge']
    assert result.passed is False
    assert result.judge_error is judge_error
    assert expected_reason in result.reason
    assert record.judge_error_count == int(judge_error)
    assert chat.call_count == attempts
    assert record.criteria_results['token'].passed
    assert not record.criteria_results['token'].judge_error

    legacy = record.model_dump()
    del legacy['judge_error_count']
    for criterion in legacy['criteria_results'].values():
        del criterion['judge_error']
    old_record = EvalRunRecord.model_validate(legacy)
    assert old_record.judge_error_count == 0
    assert not old_record.criteria_results['judge'].judge_error


def test_workspace_json_context(question, tmp_path):
    workspace = tmp_path / 'submission'
    for path, content in {
        'results/selftest.json': '{"N": 128, "T": 300}',
        'trajectories/selftest_manifest.json': '{"frames": 40, "V": 512}',
        'results/oversize.json': '{"excluded": "' + 'x' * (21 * 1024) + '"}',
        'results/invalid.json': 'not JSON',
        'other.json': '{"long": "' + 'x' * 2000 + '"}',
    }.items():
        target = workspace / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding='utf-8')
    evidence = EvidenceBundle(task_id=question.id, workspace_dir=str(workspace))
    context = build_llm_context(question=question, answer='done', evidence=evidence)

    assert 'results/selftest.json' in context and '"N": 128' in context and '"T": 300' in context
    assert 'trajectories/selftest_manifest.json' in context and '"V": 512' in context
    assert 'oversize.json' not in context
    assert 'invalid.json' not in context
    assert '[truncated]' in context
    assert len(context[context.index('Workspace JSON excerpts'):]) <= 4000


def test_workspace_json_context_handles_missing_workspace(question, tmp_path):
    evidence = EvidenceBundle(task_id=question.id, workspace_dir=str(tmp_path / 'missing'))
    context = build_llm_context(question=question, answer='done', evidence=evidence)
    assert 'Workspace JSON excerpts' not in context
