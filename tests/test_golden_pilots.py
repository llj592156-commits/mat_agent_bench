from __future__ import annotations

import pathlib
import shutil
import tempfile

from mat_bench.evaluation import EvidenceBundle, grade_question
from mat_bench.evaluation.evidence import ArtifactRecord
from mat_bench.registry import Registry

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
QB_DIR = REPO_ROOT / "question_bank"

GOLD_AIMD_C3 = """from __future__ import annotations
import json, math
from pathlib import Path

Q_E = 1.602176634e-19
K_B = 1.380649e-23

def read_xdatcar(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    scale = float(lines[1].strip())
    lattice = [[float(x) * scale for x in lines[i].split()[:3]] for i in range(2, 5)]
    symbols = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    elements = list(zip(symbols, counts))
    n_atoms = sum(counts)
    frames = []
    idx = 7
    while idx < len(lines):
        if lines[idx].strip().startswith("Direct"):
            idx += 1
            frame = [[float(x) for x in lines[idx + a].split()[:3]] for a in range(n_atoms)]
            frames.append(frame)
            idx += n_atoms
        else:
            idx += 1
    return lattice, elements, frames

def _frac_to_cart(f, lattice):
    return [
        f[0] * lattice[0][0] + f[1] * lattice[1][0] + f[2] * lattice[2][0],
        f[0] * lattice[0][1] + f[1] * lattice[1][1] + f[2] * lattice[2][1],
        f[0] * lattice[0][2] + f[1] * lattice[1][2] + f[2] * lattice[2][2],
    ]

def unwrap_trajectory(frac_positions, lattice):
    n_frames = len(frac_positions)
    n_atoms = len(frac_positions[0])
    unwrapped_frac = [[list(map(float, frac_positions[0][a])) for a in range(n_atoms)]]
    for t in range(1, n_frames):
        prev_raw, curr_raw, prev_u = frac_positions[t - 1], frac_positions[t], unwrapped_frac[-1]
        frame_u = []
        for a in range(n_atoms):
            u = []
            for d in range(3):
                df = float(curr_raw[a][d]) - float(prev_raw[a][d])
                df -= round(df)
                u.append(prev_u[a][d] + df)
            frame_u.append(u)
        unwrapped_frac.append(frame_u)
    return [[_frac_to_cart(unwrapped_frac[t][a], lattice) for a in range(n_atoms)] for t in range(n_frames)]

def compute_tmsd(unwrapped_positions, max_lag=None):
    n_frames = len(unwrapped_positions)
    n_atoms = len(unwrapped_positions[0])
    if max_lag is None:
        max_lag = n_frames - 1
    lags = list(range(max_lag + 1))
    tmsd = [0.0]
    for lag in range(1, max_lag + 1):
        count = n_frames - lag
        total = 0.0
        for t0 in range(count):
            f0, f1 = unwrapped_positions[t0], unwrapped_positions[t0 + lag]
            for a in range(n_atoms):
                dx = float(f1[a][0]) - float(f0[a][0])
                dy = float(f1[a][1]) - float(f0[a][1])
                dz = float(f1[a][2]) - float(f0[a][2])
                total += dx * dx + dy * dy + dz * dz
        tmsd.append(total / count)
    return lags, tmsd

def compute_msd(tmsd, n_mobile):
    return [float(v) / float(n_mobile) for v in tmsd]

def _ols_fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return slope, my - slope * mx

def fit_einstein_diffusivity(dt_ps, msd_angstrom2, hop_distance_angstrom, upper_frac=0.7):
    dt = [float(x) for x in dt_ps]
    msd = [float(y) for y in msd_angstrom2]
    threshold = 0.5 * (float(hop_distance_angstrom) ** 2)
    t_high_ps = float(upper_frac) * dt[-1]
    low_idx = next((i for i, v in enumerate(msd) if v >= threshold), None)
    if low_idx is None or dt[low_idx] >= t_high_ps:
        low_idx = 1
    xs = [dt[i] for i in range(low_idx, len(dt)) if dt[i] <= t_high_ps + 1e-12]
    ys = [msd[i] for i in range(low_idx, len(dt)) if dt[i] <= t_high_ps + 1e-12]
    slope, intercept = _ols_fit(xs, ys)
    d_a2_ps = slope / 6.0
    d_cm2_s = d_a2_ps * 1e-4
    return {
        "D_cm2_s": d_cm2_s,
        "D_angstrom2_ps": d_a2_ps,
        "t_low_ps": dt[low_idx],
        "t_high_ps": t_high_ps,
        "slope": slope,
        "intercept": intercept,
    }

def compute_nernst_einstein_sigma(D_cm2_s, n_mobile, volume_angstrom3, temperature_K, charge_e=1):
    v_cm3 = float(volume_angstrom3) * 1e-24
    return (float(n_mobile) * ((float(charge_e) * Q_E) ** 2) / (v_cm3 * K_B * float(temperature_K))) * float(D_cm2_s)

def compute_neff(max_tmsd_angstrom2, hop_distance_angstrom):
    return float(max_tmsd_angstrom2) / (float(hop_distance_angstrom) ** 2)

def compute_rsd_segments(unwrapped_positions, time_step_ps, n_segments, hop_distance_angstrom, full_D_cm2_s):
    n_frames = len(unwrapped_positions)
    n_mobile = len(unwrapped_positions[0])
    seg_len = n_frames // int(n_segments)
    seg_ds = []
    for s in range(int(n_segments)):
        chunk = unwrapped_positions[s * seg_len : (s + 1) * seg_len]
        lags, tmsd = compute_tmsd(chunk)
        msd = compute_msd(tmsd, n_mobile)
        dt = [l * float(time_step_ps) for l in lags]
        seg_ds.append(fit_einstein_diffusivity(dt, msd, hop_distance_angstrom, upper_frac=0.7)["D_cm2_s"])
    mean_d = sum(seg_ds) / len(seg_ds)
    std = math.sqrt(sum((d - mean_d) ** 2 for d in seg_ds) / (len(seg_ds) - 1))
    return std / float(full_D_cm2_s), seg_ds

def _cell_volume(lattice):
    a, b, c = lattice
    return abs(a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2]) + a[2]*(b[0]*c[1]-b[1]*c[0]))

def run_sample(xdatcar_path, metadata_path, output_path):
    meta = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    lattice, elements, frac = read_xdatcar(xdatcar_path)
    unwrapped = unwrap_trajectory(frac, lattice)
    n_mobile = sum(cnt for sym, cnt in elements if sym == meta["mobile_species"])
    lags, tmsd = compute_tmsd(unwrapped)
    msd = compute_msd(tmsd, n_mobile)
    dt = [l * float(meta["time_step_ps"]) for l in lags]
    fit = fit_einstein_diffusivity(dt, msd, meta["hop_distance_angstrom"], upper_frac=meta["upper_frac"])
    vol = _cell_volume(lattice)
    sigma = compute_nernst_einstein_sigma(fit["D_cm2_s"], n_mobile, vol, meta["temperature_K"], charge_e=meta["charge_e"])
    neff = compute_neff(max(tmsd), meta["hop_distance_angstrom"])
    rsd, _ = compute_rsd_segments(unwrapped, meta["time_step_ps"], meta["n_segments"], meta["hop_distance_angstrom"], fit["D_cm2_s"])
    out = {
        "D_cm2_s": fit["D_cm2_s"],
        "D_angstrom2_ps": fit["D_angstrom2_ps"],
        "sigma_S_cm": sigma,
        "neff": neff,
        "t_low_ps": fit["t_low_ps"],
        "t_high_ps": fit["t_high_ps"],
        "rsd_4seg": rsd,
        "n_mobile": int(n_mobile),
        "volume_angstrom3": vol,
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
"""

GOLD_ALIGNN_C2 = """from __future__ import annotations
import copy, json, math, random
from dataclasses import dataclass
from pathlib import Path

@dataclass
class ALIGNNConfig:
    atom_in_dim: int = 92
    bond_in_dim: int = 80
    angle_in_dim: int = 40
    hidden_dim: int = 256
    n_alignn_layers: int = 4
    n_gcn_layers: int = 4
    output_dim: int = 1

def _silu(x: float) -> float:
    return 0.0 if x < -40.0 else x / (1.0 + math.exp(-x))

def _sigmoid(x: float) -> float:
    if x < -40.0: return 0.0
    if x > 40.0: return 1.0
    return 1.0 / (1.0 + math.exp(-x))

def _layer_norm(vec: list[float], eps: float = 1e-5) -> list[float]:
    n = len(vec)
    mean = sum(vec) / n
    inv_std = 1.0 / math.sqrt(sum((v - mean) ** 2 for v in vec) / n + eps)
    return [(v - mean) * inv_std for v in vec]

class _Linear:
    def __init__(self, in_dim: int, out_dim: int, rng: random.Random):
        scale = math.sqrt(2.0 / (in_dim + out_dim))
        self.w = [[rng.gauss(0.0, scale) for _ in range(in_dim)] for _ in range(out_dim)]
        self.b = [rng.gauss(0.0, 0.05) for _ in range(out_dim)]
    def __call__(self, x: list[float]) -> list[float]:
        return [bias + sum(wij * xj for wij, xj in zip(row, x)) for row, bias in zip(self.w, self.b)]

class _EdgeGatedGraphConv:
    def __init__(self, dim: int, rng: random.Random):
        self.dim = dim
        self.src_gate = _Linear(dim, dim, rng)
        self.dst_gate = _Linear(dim, dim, rng)
        self.edge_gate = _Linear(dim, dim, rng)
        self.src_update = _Linear(dim, dim, rng)
        self.dst_update = _Linear(dim, dim, rng)
    def __call__(self, nodes, edges, edge_feats):
        n_nodes, d = len(nodes), self.dim
        new_edge_feats, sigmas = [], []
        for (u, v), ef in zip(edges, edge_feats):
            au, bv, ce = self.src_gate(nodes[u]), self.dst_gate(nodes[v]), self.edge_gate(ef)
            m = _layer_norm([au[k] + bv[k] + ce[k] for k in range(d)])
            e_next = [ef[k] + _silu(m[k]) for k in range(d)]
            new_edge_feats.append(e_next)
            sigmas.append([_sigmoid(val) for val in e_next])
        agg_num = [[0.0] * d for _ in range(n_nodes)]
        agg_den = [[1e-6] * d for _ in range(n_nodes)]
        for (u, v), sig in zip(edges, sigmas):
            msg = self.dst_update(nodes[v])
            for k in range(d):
                agg_num[u][k] += sig[k] * msg[k]
                agg_den[u][k] += sig[k]
        new_nodes = []
        for i in range(n_nodes):
            sp = self.src_update(nodes[i])
            comb = _layer_norm([sp[k] + agg_num[i][k] / agg_den[i][k] for k in range(d)])
            new_nodes.append([nodes[i][k] + _silu(comb[k]) for k in range(d)])
        return new_nodes, new_edge_feats

class ALIGNNModel:
    def __init__(self, config: ALIGNNConfig | None = None, seed: int = 42):
        self.config = config or ALIGNNConfig()
        self.seed = seed
        self.training = True
        rng = random.Random(seed)
        h = self.config.hidden_dim
        self.atom_emb = _Linear(self.config.atom_in_dim, h, rng)
        self.bond_emb = _Linear(self.config.bond_in_dim, h, rng)
        self.angle_emb = _Linear(self.config.angle_in_dim, h, rng)
        self.line_convs = [_EdgeGatedGraphConv(h, rng) for _ in range(self.config.n_alignn_layers)]
        self.atom_convs = [_EdgeGatedGraphConv(h, rng) for _ in range(self.config.n_alignn_layers)]
        self.gcn_convs = [_EdgeGatedGraphConv(h, rng) for _ in range(self.config.n_gcn_layers)]
        self.readout = _Linear(h, self.config.output_dim, rng)
    def eval(self):
        self.training = False
        return self
    def forward(self, atom_graph, line_graph):
        atom_h = [[_silu(v) for v in self.atom_emb(row)] for row in atom_graph["atom_features"]]
        bond_h = [[_silu(v) for v in self.bond_emb(row)] for row in atom_graph["bond_features"]]
        angle_h = [[_silu(v) for v in self.angle_emb(row)] for row in line_graph["angle_features"]]
        for l_conv, a_conv in zip(self.line_convs, self.atom_convs):
            bond_h, angle_h = l_conv(bond_h, line_graph["line_edges"], angle_h)
            atom_h, bond_h = a_conv(atom_h, atom_graph["bond_edges"], bond_h)
        for g_conv in self.gcn_convs:
            atom_h, bond_h = g_conv(atom_h, atom_graph["bond_edges"], bond_h)
        n = len(atom_h)
        pooled = [sum(atom_h[i][k] for i in range(n)) / n for k in range(self.config.hidden_dim)]
        out = self.readout(pooled)
        return float(out[0]) if self.config.output_dim == 1 else out
    def predict_batch(self, graphs):
        return [self.forward(g["atom_graph"], g["line_graph"]) for g in graphs]

def run_verification(sample_path, output_path):
    payload = json.loads(Path(sample_path).read_text(encoding="utf-8"))
    vcfg = payload["verification_config"]
    cfg = ALIGNNConfig(
        atom_in_dim=vcfg["atom_in_dim"], bond_in_dim=vcfg["bond_in_dim"], angle_in_dim=vcfg["angle_in_dim"],
        hidden_dim=vcfg["hidden_dim"], n_alignn_layers=vcfg["n_alignn_layers"],
        n_gcn_layers=vcfg["n_gcn_layers"], output_dim=vcfg["output_dim"],
    )
    model = ALIGNNModel(cfg, seed=vcfg["seed"]).eval()
    graphs = payload["graphs"]
    singles = [model.forward(g["atom_graph"], g["line_graph"]) for g in graphs]
    batches = model.predict_batch(graphs)
    g0 = copy.deepcopy(graphs[0])
    for idx, row in enumerate(g0["line_graph"]["angle_features"]):
        delta = 0.75 if (idx % 2 == 0) else -0.75
        for k in range(len(row)):
            row[k] += delta
    angle_delta = abs(model.forward(g0["atom_graph"], g0["line_graph"]) - singles[0])
    ag0 = graphs[0]["atom_graph"]
    perm = [2, 0, 3, 1]
    new_atoms = [None] * len(perm)
    for old_i, new_i in enumerate(perm):
        new_atoms[new_i] = copy.deepcopy(ag0["atom_features"][old_i])
    g0_perm = {
        "atom_graph": {"atom_features": new_atoms, "bond_edges": [[perm[u], perm[v]] for u, v in ag0["bond_edges"]], "bond_features": copy.deepcopy(ag0["bond_features"])},
        "line_graph": copy.deepcopy(graphs[0]["line_graph"]),
    }
    out = {
        "config": vcfg,
        "single_predictions": singles,
        "batch_predictions": batches,
        "max_single_vs_batch_diff": max(abs(s - b) for s, b in zip(singles, batches)),
        "angle_perturbation_delta": angle_delta,
        "max_permutation_diff": abs(model.forward(g0_perm["atom_graph"], g0_perm["line_graph"]) - singles[0]),
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
"""


def _grade(qid: str, module_rel: str, code_str: str, runner_fn: str, runner_args_fn):
    q_dir = QB_DIR / qid
    q = Registry(QB_DIR).get_question(qid)
    with tempfile.TemporaryDirectory() as td:
        ws = pathlib.Path(td)
        shutil.copytree(q_dir / "data", ws / "data")
        mod_path = ws / module_rel
        mod_path.parent.mkdir(parents=True, exist_ok=True)
        mod_path.write_text(code_str, encoding="utf-8")
        ns: dict = {}
        exec(compile(code_str, str(mod_path), "exec"), ns)
        ns[runner_fn](*runner_args_fn(ws))
        arts = [
            ArtifactRecord(path=str(f.relative_to(ws)).replace("\\", "/"), exists=True, size_bytes=f.stat().st_size)
            for f in ws.rglob("*") if f.is_file()
        ]
        ev = EvidenceBundle(task_id=q.id, final_answer="Done.", workspace_dir=str(ws), artifacts=arts)
        return grade_question(question=q, answer="Done.", evidence=ev, llm_cfg=None, question_dir=q_dir)


def test_aimd_c3_golden_pilot_gold_and_buggy():
    args_fn = lambda ws: (ws / "data/sample_pbc_xdatcar.vasp", ws / "data/sample_metadata.json", ws / "results/sample_metrics.json")
    gold = _grade("PILOT_aimd_2018_C3_diffusion_analysis", "src/diffusion_analysis.py", GOLD_AIMD_C3, "run_sample", args_fn)
    assert gold.passed and gold.score == 1.0

    no_pbc = _grade("PILOT_aimd_2018_C3_diffusion_analysis", "src/diffusion_analysis.py", GOLD_AIMD_C3.replace("df -= round(df)", "df = df"), "run_sample", args_fn)
    assert not no_pbc.passed and no_pbc.score <= 0.65

    no_unit = _grade("PILOT_aimd_2018_C3_diffusion_analysis", "src/diffusion_analysis.py", GOLD_AIMD_C3.replace("d_cm2_s = d_a2_ps * 1e-4", "d_cm2_s = d_a2_ps"), "run_sample", args_fn)
    assert not no_unit.passed and no_unit.score <= 0.65


def test_alignn_c2_golden_pilot_gold_and_buggy():
    args_fn = lambda ws: (ws / "data/sample_alignn_graphs.json", ws / "results/model_verification.json")
    gold = _grade("PILOT_alignn_2021_C2_model_architecture", "src/alignn_model.py", GOLD_ALIGNN_C2, "run_verification", args_fn)
    assert gold.passed and gold.score == 1.0

    no_angle = _grade(
        "PILOT_alignn_2021_C2_model_architecture",
        "src/alignn_model.py",
        GOLD_ALIGNN_C2.replace('bond_h, angle_h = l_conv(bond_h, line_graph["line_edges"], angle_h)', 'pass'),
        "run_verification",
        args_fn,
    )
    assert not no_angle.passed and no_angle.score <= 0.60

    batch_leak = _grade(
        "PILOT_alignn_2021_C2_model_architecture",
        "src/alignn_model.py",
        GOLD_ALIGNN_C2.replace(
            'return [self.forward(g["atom_graph"], g["line_graph"]) for g in graphs]',
            'ys = [self.forward(g["atom_graph"], g["line_graph"]) for g in graphs]; m = sum(ys)/len(ys); return [y - 0.1*m for y in ys]',
        ),
        "run_verification",
        args_fn,
    )
    assert not batch_leak.passed and batch_leak.score <= 0.60

    no_perm = _grade(
        "PILOT_alignn_2021_C2_model_architecture",
        "src/alignn_model.py",
        GOLD_ALIGNN_C2.replace(
            "pooled = [sum(atom_h[i][k] for i in range(n)) / n for k in range(self.config.hidden_dim)]",
            "pooled = [sum((i + 1) * atom_h[i][k] for i in range(n)) / n for k in range(self.config.hidden_dim)]",
        ),
        "run_verification",
        args_fn,
    )
    assert not no_perm.passed and no_perm.score <= 0.85
