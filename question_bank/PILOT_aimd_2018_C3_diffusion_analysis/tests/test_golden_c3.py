"""Hidden black-box behavioral tests for Golden Pilot AIMD C3."""

import importlib
import json
import math
import os
from pathlib import Path


def _workspace() -> Path:
    return Path(os.environ.get("MAT_BENCH_WORKSPACE", Path.cwd())).resolve()


def _mod(monkeypatch):
    ws = _workspace()
    monkeypatch.syspath_prepend(str(ws))
    monkeypatch.syspath_prepend(str(ws / "src"))
    if "diffusion_analysis" in importlib.sys.modules:
        del importlib.sys.modules["diffusion_analysis"]
    return importlib.import_module("diffusion_analysis")


def test_pbc_unwrapping(monkeypatch):
    mod = _mod(monkeypatch)
    lattice = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
    # Ion 0 moves +0.15 frac/frame (+1.5 A/frame) crossing PBC 3 times over 21 frames
    # Ion 1 moves -0.12 frac/frame (-1.2 A/frame) in y crossing 0->1 boundary negatively
    frac = []
    for t in range(21):
        frac.append([
            [(0.80 + 0.15 * t) % 1.0, 0.25, 0.50],
            [0.10, (0.10 - 0.12 * t) % 1.0, 0.50],
        ])
    unwrapped = mod.unwrap_trajectory(frac, lattice)
    assert len(unwrapped) == 21
    dx0 = float(unwrapped[20][0][0]) - float(unwrapped[0][0][0])
    dy1 = float(unwrapped[20][1][1]) - float(unwrapped[0][1][1])
    assert abs(dx0 - 30.0) < 1e-5, f"Expected +30.0 A unwrapped displacement, got {dx0}"
    assert abs(dy1 - (-24.0)) < 1e-5, f"Expected -24.0 A unwrapped displacement, got {dy1}"


def test_tmsd_and_msd_exact(monkeypatch):
    mod = _mod(monkeypatch)
    # 2 ions moving with constant velocity (1, 0, 0) A/frame -> per-ion MSD(lag) = lag^2, TMSD(lag) = 2 * lag^2
    traj = [[[float(t), 0.0, 0.0], [float(t) + 5.0, 0.0, 0.0]] for t in range(11)]
    lags, tmsd = mod.compute_tmsd(traj, max_lag=5)
    msd = mod.compute_msd(tmsd, 2)
    assert list(lags) == [0, 1, 2, 3, 4, 5]
    for lag in range(6):
        assert abs(float(tmsd[lag]) - 2.0 * lag * lag) < 1e-6
        assert abs(float(msd[lag]) - float(lag * lag)) < 1e-6


def test_einstein_bounds_and_units(monkeypatch):
    mod = _mod(monkeypatch)
    # Construct MSD with:
    # - ballistic non-linear start for dt < 4.0 ps (MSD < 0.5 * 2.5^2 = 3.125 A^2)
    # - exact linear diffusive regime with D_true = 0.20 A^2/ps (slope = 1.2 A^2/ps) for 4 <= dt <= 14 ps
    # - corrupted tail for dt > 14.0 ps (upper_frac = 0.7 of 20 ps) that would wreck slope if not excluded!
    dt = [0.5 * k for k in range(41)]  # 0..20.0 ps
    msd = []
    for t in dt:
        if t < 4.0:
            msd.append(0.15 * t * t)  # at t=3.5 -> 1.8375 < 3.125
        elif t <= 14.0:
            msd.append(3.2 + 1.2 * (t - 4.0))  # exact slope = 1.2 -> D = 0.20 A^2/ps = 2e-5 cm^2/s
        else:
            msd.append(15.2 + 25.0 * (t - 14.0))  # huge noisy tail beyond 0.7 * 20 ps
    res = mod.fit_einstein_diffusivity(dt, msd, hop_distance_angstrom=2.5, upper_frac=0.7)
    assert abs(float(res["t_low_ps"]) - 4.0) < 1e-6, res
    assert abs(float(res["t_high_ps"]) - 14.0) < 1e-6, res
    assert abs(float(res["D_angstrom2_ps"]) - 0.20) / 0.20 < 0.01, res
    assert abs(float(res["D_cm2_s"]) - 2.0e-5) / 2.0e-5 < 0.01, res


def test_nernst_einstein_and_neff(monkeypatch):
    mod = _mod(monkeypatch)
    # Reference: N=8, V=1000 A^3 = 1e-21 cm^3, T=1000 K, D=1e-5 cm^2/s, q=1e
    sigma = float(mod.compute_nernst_einstein_sigma(1e-5, 8, 1000.0, 1000.0, charge_e=1))
    expected_sigma = (8 * (1.602176634e-19 ** 2) / (1000.0 * 1e-24 * 1.380649e-23 * 1000.0)) * 1e-5
    assert abs(sigma - expected_sigma) / expected_sigma < 0.01, f"got {sigma}, expected {expected_sigma}"

    neff = float(mod.compute_neff(62.5, 2.5))
    assert abs(neff - 10.0) < 1e-6

    # Segment RSD: 4 identical constant-slope segments -> RSD == 0
    # Construct 4 segments of 25 frames where displacement grows with sqrt(t) identically per segment
    seg = [[[math.sqrt(t), 0.0, 0.0], [0.0, math.sqrt(t), 0.0]] for t in range(25)]
    # Offset each segment continuously so per-segment differences are identical
    traj = []
    for s in range(4):
        ox = s * 10.0
        for frame in seg:
            traj.append([[frame[0][0] + ox, frame[0][1], 0.0], [frame[1][0], frame[1][1] + ox, 0.0]])
    rsd, seg_ds = mod.compute_rsd_segments(traj, time_step_ps=0.1, n_segments=4, hop_distance_angstrom=1.0, full_D_cm2_s=1e-5)
    assert len(seg_ds) == 4
    assert abs(float(rsd)) < 1e-6, f"Identical segments should have RSD=0, got {rsd}"


def test_fixed_sample_xdatcar_ground_truth(monkeypatch):
    mod = _mod(monkeypatch)
    ws = _workspace()
    metrics_path = ws / "results" / "sample_metrics.json"
    assert metrics_path.is_file(), "results/sample_metrics.json missing"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    # Verify read_xdatcar directly against the bundled sample XDATCAR
    qdir = Path(__file__).resolve().parents[1]
    xdatcar = qdir / "data" / "sample_pbc_xdatcar.vasp"
    lattice, elements, frac = mod.read_xdatcar(str(xdatcar))
    assert len(frac) == 201 and len(frac[0]) == 8
    assert abs(float(lattice[0][0]) - 10.0) < 1e-5

    # Exact pre-computed ground truth for data/sample_pbc_xdatcar.vasp
    assert int(metrics["n_mobile"]) == 8
    assert abs(float(metrics["volume_angstrom3"]) - 1000.0) < 1e-3
    assert abs(float(metrics["t_low_ps"]) - 8.0) < 0.25
    assert abs(float(metrics["t_high_ps"]) - 14.0) < 0.25
    assert abs(float(metrics["D_cm2_s"]) - 7.496931239605133e-06) / 7.496931239605133e-06 < 0.02, metrics
    assert abs(float(metrics["sigma_S_cm"]) - 0.1115092819869418) / 0.1115092819869418 < 0.02, metrics
    assert abs(float(metrics["neff"]) - 8.438865682000646) / 8.438865682000646 < 0.02, metrics
    # Accept either population (ddof=0) or sample (ddof=1) std for 4 segments: 0.1786 .. 0.2063
    assert 0.16 <= float(metrics["rsd_4seg"]) <= 0.23, metrics
