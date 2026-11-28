"""Run a question-authored pytest check against a submitted workspace."""

import importlib.util
import math
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


# Keep extra options from changing the test target, configuration, or exit status.
_SAFE_FLAGS = {'-s', '-v', '-vv', '-x', '--disable-warnings', '--showlocals'}
_MISSING_PYTEST = 'pytest not installed in evaluator python environment'


def run_pytest_check(
    workspace_dir: Path, question_dir: Path | None, config: dict[str, Any]
) -> tuple[bool, str]:
    """Execute a script or inline test and return a bounded grading detail."""
    try:
        return _run_pytest_check(workspace_dir, question_dir, config)
    except (OSError, RuntimeError, ValueError) as exc:
        return False, f'pytest_check could not run: {exc}'[:500]


def _run_pytest_check(
    workspace_dir: Path, question_dir: Path | None, config: dict[str, Any]
) -> tuple[bool, str]:
    workspace_dir = workspace_dir.resolve()
    if not workspace_dir.is_dir():
        return False, 'workspace directory does not exist'
    if question_dir is not None:
        question_dir = question_dir.resolve()

    script = config.get('script')
    code = config.get('code')
    script_path = None
    if script is not None:
        if not isinstance(script, str) or not script.strip():
            return False, 'script must be a relative file path'
        if question_dir is None:
            return False, 'question_dir unavailable for pytest script resolution'
        script_path = (question_dir / script).resolve()
        if Path(script).anchor or not script_path.is_relative_to(question_dir):
            return False, 'pytest script must stay inside question_dir'
        if not script_path.is_file():
            return False, f'pytest script does not exist: {script}'[:500]
    elif not isinstance(code, str) or not code.strip():
        return False, 'pytest_check requires a script or nonempty code'

    nodeid = config.get('nodeid')
    if nodeid is not None and (not isinstance(nodeid, str) or not nodeid.strip()):
        return False, 'nodeid must be a nonempty string or null'
    timeout_sec = config.get('timeout_sec', 60)
    if type(timeout_sec) not in (int, float) or (
        isinstance(timeout_sec, float) and not math.isfinite(timeout_sec)
    ):
        return False, 'timeout_sec must be a finite number'
    timeout_sec = max(5, min(300, timeout_sec))

    args = config.get('args', [])
    if not isinstance(args, list) or any(
        not isinstance(arg, str) or arg not in _SAFE_FLAGS for arg in args
    ):
        return False, 'unsupported pytest args'

    python_path = config.get('python_path', ['src', '.'])
    if not isinstance(python_path, list) or any(
        not isinstance(entry, str) for entry in python_path
    ):
        return False, 'python_path must be a list of relative workspace directories'
    paths = []
    for entry in python_path:
        path = (workspace_dir / entry).resolve()
        if Path(entry).anchor or not path.is_relative_to(workspace_dir):
            return False, 'python_path entries must stay inside workspace_dir'
        if path.is_dir():
            paths.append(str(path))

    if importlib.util.find_spec('pytest') is None:
        return False, _MISSING_PYTEST

    env = os.environ.copy()
    env.pop('PYTEST_ADDOPTS', None)
    env.pop('PYTEST_PLUGINS', None)
    env['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
    env['MAT_BENCH_WORKSPACE'] = str(workspace_dir)
    env.pop('MAT_BENCH_QUESTION_DIR', None)
    if question_dir is not None:
        env['MAT_BENCH_QUESTION_DIR'] = str(question_dir)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONIOENCODING'] = 'utf-8'
    if paths:
        if env.get('PYTHONPATH'):
            paths.append(env['PYTHONPATH'])
        env['PYTHONPATH'] = os.pathsep.join(paths)

    with ExitStack() as stack:
        if script_path is None:
            temp_dir = stack.enter_context(TemporaryDirectory(dir=workspace_dir))
            script_path = Path(temp_dir) / 'test_inline.py'
            script_path.write_text(code, encoding='utf-8')
        target = str(script_path) if nodeid is None else f'{script_path}::{nodeid}'
        try:
            result = subprocess.run(
                [
                    sys.executable, '-m', 'pytest', target, '-q', '--tb=short',
                    '-o', 'addopts=', '-p', 'no:cacheprovider', *args,
                ],
                cwd=str(workspace_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return False, f'pytest timed out after {timeout_sec:g}s'

    if result.returncode == 0:
        return True, 'pytest passed'
    if result.stderr.strip().endswith('No module named pytest'):
        return False, _MISSING_PYTEST
    lines = (result.stdout + '\n' + result.stderr).splitlines()
    details = [
        line.strip() for line in lines
        if line.startswith(('E ', 'FAILED ', 'ERROR'))
    ]
    output = ' '.join(details or [line.strip() for line in lines if line.strip()][-4:])
    return False, f'pytest failed (exit {result.returncode}): {output}'[:500]
