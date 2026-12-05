"""Built-in multi-track seed conjectures for Outer-Loop Proof-Discovery RSI on Erdős #500.

Covers all 3 moonshot representation tracks + known-true/known-false controls:
- Track 1 (`fourier-spectral`): codegree operator spectrum, Schatten traces, and Fourier SOS.
- Track 2 (`orientation-extraction`): direct global oriented-graph extraction Gamma = Phi(H).
- Track 3 (`peeling-potential`): link-graph Turan/Mantel & local-modification potentials.
- Controls: exact 5/9 target + known Balogh-Clemen-Lidicky l2 bound + deliberate false control.
"""

from __future__ import annotations

from typing import Any

SEED_CONJECTURES: list[dict[str, Any]] = [
    {
        "name": "bcl_2022_l2_codegree_bound",
        "track": "fourier-spectral",
        "require_regular": False,
        "hypothesis": "Balogh-Clemen-Lidicky (2022) l2-norm theorem: E[W(x,y)^2] <= 1/3 for all K_4^3-free 3-graphs (known true control; tight on Turan, slack on Brown/Kostochka).",
        "code": """
def conjecture_margin(T, x, W, d, ops):
    # E_{x,y}[W(x,y)^2] <= 1/3  <==>  1/3 - sum_{i,j} x_i x_j W_{ij}^2 >= 0
    l2 = ops.sum((W * W) * ops.outer(x, x))
    return (1.0 / 3.0) - l2
""",
    },
    {
        "name": "codegree_neg_semidef_on_1perp",
        "track": "fourier-spectral",
        "require_regular": True,
        "hypothesis": "2nd-order blow-up concavity: on extremal degree-regular K_4^3-free 3-graphons, the codegree operator W restricted to 1^perp is negative semidefinite (lambda_max(W|_{1^perp}) <= 0); tight on Brown.",
        "code": """
def conjecture_margin(T, x, W, d, ops):
    # Weighted operator K = diag(sqrt(x)) W diag(sqrt(x)), projected orthogonally to u = sqrt(x)!
    sx = ops.sqrt(ops.clamp(x, lo=1e-12))
    u = sx / ops.sqrt(ops.clamp(ops.sum(sx * sx), lo=1e-12))
    K = ops.outer(sx, sx) * W
    P = ops.eye(len(x)) - ops.outer(u, u)
    K_perp = ops.matmul(ops.matmul(P, K), P)
    ev = ops.eigvalsh(K_perp)
    # Conjecture: max eigenvalue on 1^perp <= 0 (note: holds on extremal limits, may fail on non-extremal regular!)
    return -ops.max(ev)
""",
    },
    {
        "name": "schatten_cubic_trace_inequality",
        "track": "fourier-spectral",
        "require_regular": True,
        "hypothesis": "Schatten cubic codegree trace: for degree-regular K_4^3-free 3-graphons, Tr(W^3) <= d^3 (equivalently sum_{i>=1} lambda_i^3 <= 0).",
        "code": """
def conjecture_margin(T, x, W, d, ops):
    sx = ops.sqrt(ops.clamp(x, lo=1e-12))
    K = ops.outer(sx, sx) * W
    K2 = ops.matmul(K, K)
    tr3 = ops.sum(K2 * K)
    return (d * d * d) - tr3
""",
    },
    {
        "name": "direct_codegree_orient_fdf_probe",
        "track": "orientation-extraction",
        "require_regular": False,
        "hypothesis": "Track 2 seed: extract a soft undirected 2-graph rho_tilde from thresholded codegrees (W_ij > d) and test Razborov's Fon-der-Flaass 2-graph upper bound d <= (3*rho - K3)/2 - (3/4)*rho^2.",
        "code": """
def conjecture_margin(T, x, W, d, ops):
    # Soft undirected 2-graph G_ij = sigmoid(20 * (W_ij - 0.5)) (approximates cross-part graph in Turan/Brown)
    z = ops.clamp(20.0 * (W - 0.5), lo=-20.0, hi=20.0)
    G = 1.0 / (1.0 + ops.exp(-z))
    # Zero diagonal for simple 2-graph
    G = G * (1.0 - ops.eye(len(x)))
    xx = ops.outer(x, x)
    rho = ops.sum(G * xx)
    # Triangle density K3 = sum_{i,j,k} x_i x_j x_k G_ij G_ik G_jk
    Gx = G * x.reshape((1, -1)) if hasattr(x, "reshape") else ops.einsum("ij,j->ij", G, x)
    K3 = ops.einsum("ij,ik,jk,i,j,k->", G, G, G, x, x, x)
    fdf_ub = 0.5 * (3.0 * rho - K3) - 0.75 * rho * rho
    return fdf_ub - d
""",
    },
    {
        "name": "turan_density_5_9_baseline",
        "track": "peeling-potential",
        "require_regular": False,
        "hypothesis": "Baseline Erdős #500 target d <= 5/9 (tight on all 5/9 extremal families; calibrates the GPU adversary on the exact extremal manifold).",
        "code": """
def conjecture_margin(T, x, W, d, ops):
    return (5.0 / 9.0) - d
""",
    },
    {
        "name": "control_false_half_density",
        "track": "control",
        "require_regular": False,
        "hypothesis": "Deliberately FALSE control conjecture (d <= 1/2) to verify instant Gate 1 refutation on Turan (d = 5/9).",
        "code": """
def conjecture_margin(T, x, W, d, ops):
    return 0.5 - d
""",
    },
]


def get_seed_conjectures(track: str | None = None) -> list[dict[str, Any]]:
    if not track or track == "all":
        return list(SEED_CONJECTURES)
    return [c for c in SEED_CONJECTURES if c["track"] == track]
