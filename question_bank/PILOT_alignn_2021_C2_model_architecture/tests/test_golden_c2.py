from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path

import alignn_model as am


def _as_float(val) -> float:
    if isinstance(val, (list, tuple)):
        return float(val[0])
    if hasattr(val, "item"):
        return float(val.item())
    return float(val)


def _k4_edges() -> list[list[int]]:
    return [[u, v] for u in range(4) for v in range(4) if u != v]


def _tbp_edges() -> list[list[int]]:
    undir = [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3), (3, 1), (4, 1), (4, 2), (4, 3)]
    return [[u, v] for a, b in undir for (u, v) in ((a, b), (b, a))]


def _make_unseen_graph(n_atoms: int, bond_edges: list[list[int]], seed: int) -> dict:
    rng = random.Random(seed)
    atom_features = [[rng.uniform(-0.5, 1.0) for _ in range(92)] for _ in range(n_atoms)]
    bond_features = [[rng.uniform(0.0, 1.0) for _ in range(80)] for _ in bond_edges]
    line_edges = []
    for i, (u1, v1) in enumerate(bond_edges):
        for j, (u2, v2) in enumerate(bond_edges):
            if v1 == u2 and u1 != v2:
                line_edges.append([i, j])
    angle_features = [[rng.uniform(0.0, 1.0) for _ in range(40)] for _ in line_edges]
    return {
        "atom_graph": {
            "atom_features": atom_features,
            "bond_edges": bond_edges,
            "bond_features": bond_features,
        },
        "line_graph": {
            "line_edges": line_edges,
            "angle_features": angle_features,
        },
    }


def _permute_graph(g: dict, atom_perm: list[int], bond_perm: list[int]) -> dict:
    ag = g["atom_graph"]
    lg = g["line_graph"]
    n_atoms = len(ag["atom_features"])
    n_bonds = len(ag["bond_edges"])

    new_atoms = [None] * n_atoms
    for old_i, new_i in enumerate(atom_perm):
        new_atoms[new_i] = copy.deepcopy(ag["atom_features"][old_i])

    new_bond_edges = [None] * n_bonds
    new_bond_feats = [None] * n_bonds
    for old_b, new_b in enumerate(bond_perm):
        u, v = ag["bond_edges"][old_b]
        new_bond_edges[new_b] = [atom_perm[u], atom_perm[v]]
        new_bond_feats[new_b] = copy.deepcopy(ag["bond_features"][old_b])

    new_line_edges = [[bond_perm[b1], bond_perm[b2]] for b1, b2 in lg["line_edges"]]
    new_line_edges = list(reversed(new_line_edges))
    new_angle_feats = list(reversed(copy.deepcopy(lg["angle_features"])))

    return {
        "atom_graph": {
            "atom_features": new_atoms,
            "bond_edges": new_bond_edges,
            "bond_features": new_bond_feats,
        },
        "line_graph": {
            "line_edges": new_line_edges,
            "angle_features": new_angle_feats,
        },
    }


def test_architecture_and_dimensions():
    cfg_default = am.ALIGNNConfig()
    assert cfg_default.atom_in_dim == 92
    assert cfg_default.bond_in_dim == 80
    assert cfg_default.angle_in_dim == 40
    assert cfg_default.hidden_dim == 256
    assert cfg_default.n_alignn_layers == 4
    assert cfg_default.n_gcn_layers == 4
    assert cfg_default.output_dim == 1

    cfg = am.ALIGNNConfig(hidden_dim=16, n_alignn_layers=2, n_gcn_layers=2)
    model = am.ALIGNNModel(cfg, seed=7).eval()
    g = _make_unseen_graph(4, _k4_edges(), seed=101)
    y1 = _as_float(model.forward(g["atom_graph"], g["line_graph"]))
    y2 = _as_float(model.forward(g["atom_graph"], g["line_graph"]))
    assert math.isfinite(y1)
    assert abs(y1 - y2) < 1e-12


def test_single_vs_batch_consistency():
    cfg = am.ALIGNNConfig(hidden_dim=16, n_alignn_layers=2, n_gcn_layers=2)
    model = am.ALIGNNModel(cfg, seed=17).eval()
    g1 = _make_unseen_graph(4, _k4_edges(), seed=201)
    g2 = _make_unseen_graph(5, _tbp_edges(), seed=202)
    g3 = _make_unseen_graph(4, _k4_edges(), seed=203)
    batch = [g1, g2, g3]

    singles = [_as_float(model.forward(g["atom_graph"], g["line_graph"])) for g in batch]
    batched = [_as_float(y) for y in model.predict_batch(batch)]
    assert len(batched) == len(singles) == 3
    for s, b in zip(singles, batched):
        assert math.isfinite(s) and math.isfinite(b)
        assert abs(s - b) < 1e-6, f"Single vs batch mismatch: {s} vs {b}"
    assert max(singles) - min(singles) > 1e-5, f"Model collapsed to constant: {singles}"


def test_angle_perturbation_sensitivity():
    cfg = am.ALIGNNConfig(hidden_dim=16, n_alignn_layers=2, n_gcn_layers=2)
    model = am.ALIGNNModel(cfg, seed=29).eval()
    g = _make_unseen_graph(4, _k4_edges(), seed=303)
    y_base = _as_float(model.forward(g["atom_graph"], g["line_graph"]))

    # 1. Asymmetric angle-only shear perturbation (realistic crystal angle distortion)
    g_ang = copy.deepcopy(g)
    for idx, row in enumerate(g_ang["line_graph"]["angle_features"]):
        delta = 0.75 if (idx % 2 == 0) else -0.75
        for k in range(len(row)):
            row[k] += delta
    y_ang = _as_float(model.forward(g_ang["atom_graph"], g_ang["line_graph"]))
    assert math.isfinite(y_ang)
    assert abs(y_ang - y_base) > 1e-4, f"Output insensitive to line-graph angle perturbation: {y_base} vs {y_ang}"

    # 2. Smooth finite-difference directional derivative wrt angle features
    eps = 1e-4
    g_plus = copy.deepcopy(g)
    g_minus = copy.deepcopy(g)
    for idx, (r_p, r_m) in enumerate(zip(g_plus["line_graph"]["angle_features"], g_minus["line_graph"]["angle_features"])):
        sign = 1.0 if (idx % 2 == 0) else -1.0
        for k in range(0, 20):
            r_p[k] += sign * eps
            r_m[k] -= sign * eps
    y_plus = _as_float(model.forward(g_plus["atom_graph"], g_plus["line_graph"]))
    y_minus = _as_float(model.forward(g_minus["atom_graph"], g_minus["line_graph"]))
    deriv = (y_plus - y_minus) / (2.0 * eps)
    assert math.isfinite(deriv) and abs(deriv) > 1e-5, f"Vanishing/invalid angle gradient: {deriv}"

    # 3. Bond-only and atom-only perturbations must also affect output
    g_bond = copy.deepcopy(g)
    for idx, row in enumerate(g_bond["atom_graph"]["bond_features"]):
        delta = 0.5 if (idx % 2 == 0) else -0.5
        for k in range(len(row)):
            row[k] += delta
    y_bond = _as_float(model.forward(g_bond["atom_graph"], g_bond["line_graph"]))
    assert abs(y_bond - y_base) > 1e-4, "Output insensitive to bond features"

    g_atom = copy.deepcopy(g)
    for idx, row in enumerate(g_atom["atom_graph"]["atom_features"]):
        delta = 0.5 if (idx % 2 == 0) else -0.5
        for k in range(len(row)):
            row[k] += delta
    y_atom = _as_float(model.forward(g_atom["atom_graph"], g_atom["line_graph"]))
    assert abs(y_atom - y_base) > 1e-4, "Output insensitive to atom features"


def test_permutation_invariance_and_report():
    cfg = am.ALIGNNConfig(hidden_dim=16, n_alignn_layers=2, n_gcn_layers=2)
    model = am.ALIGNNModel(cfg, seed=42).eval()
    g = _make_unseen_graph(4, _k4_edges(), seed=404)
    y_orig = _as_float(model.forward(g["atom_graph"], g["line_graph"]))

    atom_perm = [2, 0, 3, 1]
    bond_perm = list(range(len(g["atom_graph"]["bond_edges"])))
    random.Random(99).shuffle(bond_perm)
    g_perm = _permute_graph(g, atom_perm, bond_perm)
    y_perm = _as_float(model.forward(g_perm["atom_graph"], g_perm["line_graph"]))
    assert abs(y_perm - y_orig) < 1e-6, f"Not permutation-invariant: {y_orig} vs {y_perm}"

    sample_path = Path("data/sample_alignn_graphs.json")
    report_path = Path("results/model_verification.json")
    assert sample_path.exists() and report_path.exists()
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))

    vcfg = sample["verification_config"]
    rcfg = report["config"]
    for key in ["atom_in_dim", "bond_in_dim", "angle_in_dim", "hidden_dim", "n_alignn_layers", "n_gcn_layers", "output_dim"]:
        assert int(rcfg[key]) == int(vcfg[key]), f"Config mismatch for {key}"

    model_s = am.ALIGNNModel(
        am.ALIGNNConfig(
            atom_in_dim=vcfg["atom_in_dim"],
            bond_in_dim=vcfg["bond_in_dim"],
            angle_in_dim=vcfg["angle_in_dim"],
            hidden_dim=vcfg["hidden_dim"],
            n_alignn_layers=vcfg["n_alignn_layers"],
            n_gcn_layers=vcfg["n_gcn_layers"],
            output_dim=vcfg["output_dim"],
        ),
        seed=vcfg["seed"],
    ).eval()
    graphs = sample["graphs"]
    live_single = [_as_float(model_s.forward(gr["atom_graph"], gr["line_graph"])) for gr in graphs]
    live_batch = [_as_float(y) for y in model_s.predict_batch(graphs)]
    rep_single = [float(x) for x in report["single_predictions"]]
    rep_batch = [float(x) for x in report["batch_predictions"]]
    assert len(rep_single) == len(rep_batch) == len(graphs)
    for a, b, c, d in zip(live_single, live_batch, rep_single, rep_batch):
        assert abs(a - b) < 1e-6
        assert abs(a - c) < 1e-5, f"Reported single_predictions do not match model output: {c} vs {a}"
        assert abs(b - d) < 1e-5, f"Reported batch_predictions do not match model output: {d} vs {b}"

    assert float(report["max_single_vs_batch_diff"]) < 1e-6
    assert float(report["angle_perturbation_delta"]) > 1e-4
    assert float(report["max_permutation_diff"]) < 1e-6
