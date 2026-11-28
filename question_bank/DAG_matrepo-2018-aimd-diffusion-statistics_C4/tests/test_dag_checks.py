"""Self-contained checks copied into exported DAG question directories."""

import importlib
import json
import math
import os
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path


def _workspace():
    return Path(os.environ.get("MAT_BENCH_WORKSPACE", Path.cwd())).resolve()


def _artifact(workspace, filename):
    path = workspace / filename
    if path.is_file():
        return path
    suffix = Path(filename).parts
    matches = [
        p for p in workspace.rglob(path.name)
        if p.is_file() and p.parts[-len(suffix):] == suffix
    ]
    assert len(matches) == 1, f"Expected one {filename!r}, found {len(matches)}"
    return matches[0]


def _module_name(filename):
    path = Path(filename)
    parts = path.with_suffix("").parts[1:]
    if path.name == "__init__.py":
        parts = parts[:-1]
    return ".".join(parts)


def check_python_files(filenames, monkeypatch):
    workspace = _workspace()
    monkeypatch.syspath_prepend(str(workspace))
    monkeypatch.syspath_prepend(str(workspace / "src"))
    with tempfile.TemporaryDirectory() as scratch:
        for index, filename in enumerate(filenames):
            path = _artifact(workspace, filename)
            py_compile.compile(str(path), str(Path(scratch) / f"{index}.pyc"), doraise=True)
            if filename.startswith("src/") and path.name != "__main__.py":
                module = _module_name(filename)
                if module and all(part.isidentifier() for part in module.split(".")):
                    loaded = importlib.import_module(module)
                    assert Path(loaded.__file__).resolve() == path.resolve(), module


def _reject_constant(value):
    raise ValueError(f"Invalid JSON numeric constant: {value}")


def _load_json(filename):
    path = _artifact(_workspace(), filename)
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    assert isinstance(data, dict), f"{filename} must contain a JSON object"
    return data


def _objects(value):
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _objects(item)
    elif isinstance(value, list):
        for item in value:
            yield from _objects(item)


def _assert_finite(value, location):
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite(item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite(item, f"{location}[{index}]")
    elif isinstance(value, float):
        assert math.isfinite(value), f"{location} must be finite"


def check_json_schema_and_finiteness(artifacts):
    for filename, (keys, record_keys) in artifacts.items():
        data = _load_json(filename)
        assert not (missing := set(keys) - data.keys()), f"{filename} missing {sorted(missing)}"
        if record_keys:
            records = [record for record in _objects(data) if record.keys() & set(record_keys)]
            assert records, f"{filename} has no records with {record_keys}"
            for record in records:
                assert not (missing := set(record_keys) - record.keys()), (
                    f"{filename} record missing {sorted(missing)}"
                )
        _assert_finite(data, filename)


def _number(record, key):
    value = record[key]
    assert type(value) in (int, float) and math.isfinite(value), f"{key} must be finite and numeric"
    return value


ION_COUNT_KEYS = ("n_mobile_ions", "num_mobile_ions", "N")
VOLUME_KEYS = (
    "cell_volume_angstrom3", "volume_angstrom3", "cell_volume_A3", "volume_A3",
    "V_A3", "V_angstrom3", "volume_A^3", "V", "cell_volume", "volume",
)
LATTICE_KEYS = ("lattice_matrix", "lattice_vectors_angstrom", "lattice_vectors", "lattice", "cell")
TEMPERATURE_KEYS = ("temperature_K", "T_K", "temperature_kelvin", "temperature", "T")
IDENTITY_FIELDS = ("material", "formula", "run_id", "trajectory_id")


def _first_field(record, keys):
    return next((key for key in keys if key in record), None)


def _cell_volume(record, key):
    if key not in LATTICE_KEYS:
        return _number(record, key)
    matrix = record[key]
    assert isinstance(matrix, list) and len(matrix) == 3 and all(
        isinstance(row, list) and len(row) == 3 for row in matrix
    ), f"{key} must be a 3x3 lattice matrix in Angstrom"
    assert all(
        type(value) in (float, int) and math.isfinite(value) for row in matrix for value in row
    ), f"{key} must be finite and numeric"
    (a, b, c), (d, e, f), (g, h, i) = matrix
    return abs(a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g))


def _workspace_json_records(workspace):
    for path in sorted(workspace.rglob("*.json")):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, ValueError):
            continue  # Only declared artifacts have a JSON validity requirement.
        yield from _objects(data)


def _transport_fields(record, manifest):
    fields = []
    for aliases in (ION_COUNT_KEYS, VOLUME_KEYS + LATTICE_KEYS, TEMPERATURE_KEYS):
        key = _first_field(record, aliases)
        if key is not None:
            fields.append((record, key))
        else:
            key = _first_field(manifest, aliases)
            if key is None:
                return None
            fields.append((manifest, key))
    return fields


def _manifest_match(result, manifest):
    fields = [key for key in IDENTITY_FIELDS if key in result and key in manifest]
    if any(result[key] != manifest[key] for key in fields):
        return None
    result_temp = _first_field(result, TEMPERATURE_KEYS)
    manifest_temp = _first_field(manifest, TEMPERATURE_KEYS)
    if result_temp is not None and manifest_temp is not None:
        if result[result_temp] != manifest[manifest_temp]:
            return None
        return len(fields) + 1
    return len(fields)


def _nernst_einstein_inputs(result, manifests):
    fields = _transport_fields(result, {})
    if fields is not None:
        matches = [fields]
    else:
        ranked = {}
        for manifest in manifests:
            match = _manifest_match(result, manifest)
            if match is not None and (candidate := _transport_fields(result, manifest)) is not None:
                ranked.setdefault(match, []).append(candidate)
        if not ranked:
            return None
        matches = ranked[max(ranked)]

    values = {
        (_number(*count), _cell_volume(*volume), _number(*temperature))
        for count, volume, temperature in matches
    }
    assert len(values) == 1, "Ambiguous Nernst-Einstein inputs: identify the matching material or run"
    count, volume, temperature = values.pop()
    assert count > 0 and math.isfinite(volume) and volume > 0 and temperature > 0, (
        "Nernst-Einstein requires positive ion count, cell volume and absolute temperature"
    )
    return count, volume, temperature


def _check_nernst_einstein(filename, record, diffusion_key, manifests):
    inputs = _nernst_einstein_inputs(record, manifests)
    if inputs is None:
        return
    count, volume_angstrom3, temperature = inputs
    charge = 1.602176634e-19
    boltzmann = 1.380649e-23
    diffusivity = _number(record, diffusion_key)
    expected = count * charge**2 * diffusivity / (volume_angstrom3 * 1e-24 * boltzmann * temperature)
    actual = _number(record, "sigma_S_per_cm")
    assert math.isfinite(expected) and math.isclose(actual, expected, rel_tol=1e-3), (
        f"{filename}: Nernst-Einstein conductivity is {expected:.6g} S/cm, reported {actual:.6g} S/cm"
    )


def check_json_mathematical_consistency(filenames):
    diffusion = {"true_D_cm2_per_s", "recovered_D_cm2_per_s", "relative_error"}
    conductivity = {"sigma_S_per_cm", "sigma_tmsd_S_per_cm"}
    manifests = None
    for filename in filenames:
        for record in _objects(_load_json(filename)):
            if diffusion <= record.keys():
                true = _number(record, "true_D_cm2_per_s")
                recovered = _number(record, "recovered_D_cm2_per_s")
                assert true != 0, f"{filename}: relative_error requires a nonzero true D"
                expected = abs(recovered - true) / abs(true)
                assert math.isclose(_number(record, "relative_error"), expected, abs_tol=1e-3, rel_tol=0), (
                    f"{filename}: relative_error disagrees with the reported diffusivities"
                )
            if conductivity <= record.keys():
                assert math.isclose(
                    _number(record, "sigma_S_per_cm"), _number(record, "sigma_tmsd_S_per_cm"), rel_tol=1e-3
                ), f"{filename}: conductivity estimates disagree"
            diffusion_key = _first_field(record, ("recovered_D_cm2_per_s", "D_cm2_per_s"))
            if diffusion_key and "sigma_S_per_cm" in record:
                if _transport_fields(record, {}) is not None:
                    _check_nernst_einstein(filename, record, diffusion_key, ())
                else:
                    if manifests is None:
                        manifests = list(_workspace_json_records(_workspace()))
                    _check_nernst_einstein(filename, record, diffusion_key, manifests)
            for key in ("window_low_angstrom2", "neff"):
                if key in record:
                    assert _number(record, key) > 0, f"{filename}: {key} must be positive"


def check_workspace_unit_tests_or_cli_help(cli_files, monkeypatch):
    workspace = _workspace()
    monkeypatch.syspath_prepend(str(workspace))
    monkeypatch.syspath_prepend(str(workspace / "src"))
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(str(path) for path in (workspace / "src", workspace)),
    }
    for filename in cli_files:
        path = _artifact(workspace, filename)
        if filename.startswith("src/") and all(part.isidentifier() for part in _module_name(filename).split(".")):
            module = importlib.import_module(_module_name(filename))
            assert Path(module.__file__).resolve() == path.resolve(), filename
        else:
            result = subprocess.run(
                [sys.executable, str(path), "--help"], cwd=workspace, env=env,
                capture_output=True, text=True, timeout=15,
            )
            output = result.stdout + result.stderr
            assert "ImportError" not in output and "ModuleNotFoundError" not in output and "SyntaxError" not in output, output
            assert result.returncode in (0, 2), output
    if (workspace / "tests").is_dir():
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
            cwd=workspace, env=env, capture_output=True, text=True, timeout=40,
        )
        assert result.returncode in (0, 5), result.stdout + result.stderr


def test_python_files_compile_and_import(monkeypatch):
    check_python_files(
        ('src/aimd_stats/__init__.py',
         'src/aimd_stats/msd.py',
         'src/aimd_stats/cli.py'), monkeypatch
    )


def test_json_schema_and_finiteness():
    check_json_schema_and_finiteness(
        {'results/c4_engine_selftest.json': (('true_D_cm2_per_s',
                                              'recovered_D_cm2_per_s',
                                              'relative_error',
                                              'fitted_short_time_exponent',
                                              'window_low_angstrom2',
                                              'window_high_fraction_ttot',
                                              'neff',
                                              'sigma_S_per_cm',
                                              'engine_version'),
                                             ())}
    )


def test_json_mathematical_consistency():
    check_json_mathematical_consistency(('results/c4_engine_selftest.json',))


def test_workspace_unit_tests_or_cli_help(monkeypatch):
    check_workspace_unit_tests_or_cli_help(('src/aimd_stats/cli.py',), monkeypatch)
