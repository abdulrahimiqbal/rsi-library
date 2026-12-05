"""Serverless Modal NVIDIA A100 / L4 Adversarial Refuter for Outer-Loop Proof-Discovery RSI.

Given ANY candidate mathematical inequality `conjecture_margin(T, x, W, d, ops) >= 0`
on K_4^(3)-free 3-graphons (T, x), dispatches a two-phase CUDA attack on Modal:
  Phase 1: Batched differentiable continuous 3-graphon optimization + exact K_4^3 repair.
  Phase 2: Batched discrete parallel-tempering over exact K_4^3-free (H, Gamma) blow-ups
           (handles non-differentiable spectral/eigenvalue/combinatorial conjectures too!).

Every candidate counterexample returned by the GPU is independently re-verified for
exact K_4^(3)-freeness on CPU before a refutation is accepted.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

from ..gateway.modal_client import ModalClient
from .extremal_bank import verify_k4_free_blowup


def load_modal_client(repo_root: str | Path | None = None) -> ModalClient:
    """Create a ModalClient from process env, falling back to `.env` in repo root."""
    client = ModalClient.from_env()
    if client.enabled:
        return client
    candidates = []
    if repo_root is not None:
        candidates.append(Path(repo_root) / ".env")
    candidates.append(Path.cwd() / ".env")
    candidates.append(Path(__file__).resolve().parents[2] / ".env")
    for env_path in candidates:
        if not env_path.exists():
            continue
        env_map: dict[str, str] = {}
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            env_map[k.strip()] = v.strip().strip("\"'")
        url = env_map.get("RSI_MODAL_BASE_URL", "")
        sec = env_map.get("RSI_MODAL_SHARED_SECRET", "")
        if url and sec:
            return ModalClient(url, sec)
    return client


@dataclass
class RefutationResult:
    """Outcome of a Modal GPU adversarial attack against a candidate conjecture."""

    ok: bool
    survived: bool
    min_margin: float
    counterexample: dict[str, Any] | None
    gpu_name: str
    gpu_seconds: float
    logs: str
    error: str | None = None


_GPU_HARNESS_TEMPLATE = r'''
import json, math, time
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(__SEED__)
t0 = time.perf_counter()

class TorchOps:
    """Unified differentiable math ops dispatching directly to PyTorch on GPU."""
    @staticmethod
    def einsum(eq, *args): return torch.einsum(eq, *args)
    @staticmethod
    def sum(a, axis=None, keepdims=False):
        return a.sum() if axis is None else a.sum(dim=axis, keepdim=keepdims)
    @staticmethod
    def mean(a, axis=None, keepdims=False):
        return a.mean() if axis is None else a.mean(dim=axis, keepdim=keepdims)
    @staticmethod
    def max(a, axis=None):
        return a.max() if axis is None else a.max(dim=axis).values
    @staticmethod
    def min(a, axis=None):
        return a.min() if axis is None else a.min(dim=axis).values
    @staticmethod
    def abs(a): return torch.abs(a)
    @staticmethod
    def sqrt(a): return torch.sqrt(torch.clamp(a, min=0.0))
    @staticmethod
    def clamp(a, lo=None, hi=None): return torch.clamp(a, min=lo, max=hi)
    @staticmethod
    def relu(a): return torch.relu(a)
    @staticmethod
    def exp(a): return torch.exp(a)
    @staticmethod
    def log(a): return torch.log(torch.clamp(a, min=1e-12))
    @staticmethod
    def matmul(a, b): return torch.matmul(a, b)
    @staticmethod
    def diag(a): return torch.diag(a)
    @staticmethod
    def trace(a): return torch.trace(a)
    @staticmethod
    def eye(n): return torch.eye(n, device=device, dtype=torch.float64)
    @staticmethod
    def ones(shape): return torch.ones(shape, device=device, dtype=torch.float64)
    @staticmethod
    def zeros(shape): return torch.zeros(shape, device=device, dtype=torch.float64)
    @staticmethod
    def where(c, a, b): return torch.where(c, a, b)
    @staticmethod
    def eigvalsh(M): return torch.linalg.eigvalsh(0.5 * (M + M.T))
    @staticmethod
    def outer(a, b): return torch.outer(a, b)
    @staticmethod
    def as_scalar(a): return a.reshape(()) if isinstance(a, torch.Tensor) else torch.tensor(float(a), device=device, dtype=torch.float64)

ops = TorchOps()

# --- USER CONJECTURE CODE ---
__CONJECTURE_CODE__
# --- END USER CONJECTURE CODE ---

REQUIRE_REGULAR = __REQUIRE_REGULAR__
REGULAR_TOL = __REGULAR_TOL__
MS = __MS__
TIME_BUDGET = __TIME_BUDGET__

def eval_single_blowup(m, e3_mask, g2_mat, x_vec, tris):
    """Build exact K_4^3-free tensor T[m,m,m] (float64) and evaluate conjecture_margin."""
    T = torch.zeros((m, m, m), device=device, dtype=torch.float64)
    for idx, (a, b, c) in enumerate(tris):
        if e3_mask[idx]:
            T[a, b, c] = T[a, c, b] = T[b, a, c] = T[b, c, a] = T[c, a, b] = T[c, b, a] = 1.0
    for i in range(m):
        for j in range(m):
            if i != j and g2_mat[i][j]:
                T[i, i, j] = T[i, j, i] = T[j, i, i] = 1.0
    x = torch.tensor(x_vec, device=device, dtype=torch.float64)
    x = x / torch.clamp(x.sum(), min=1e-12)
    W = torch.einsum("ijk,k->ij", T, x)
    deg = W @ x
    d = (deg * x).sum()
    active = x > 1e-6
    deg_spread = float((deg[active].max() - deg[active].min()).item()) if active.any() else 0.0
    margin = float(ops.as_scalar(conjecture_margin(T, x, W, d, ops)).item())
    return margin, float(d.item()), deg_spread

def repair_hg_cpu(m, e3_scores, g2_scores, tris):
    """Exact greedy repair into a 100% K_4^3-free discrete (H, Gamma) blow-up."""
    g2 = [[0]*m for _ in range(m)]
    pairs = []
    for i in range(m):
        for j in range(i+1, m):
            s_ij = g2_scores[i][j]
            s_ji = g2_scores[j][i]
            if max(s_ij, s_ji) > 0.5:
                pairs.append((max(s_ij, s_ji), i, j, 1 if s_ij >= s_ji else 2))
    pairs.sort(reverse=True)
    for _, i, j, dr in pairs:
        if dr == 1: g2[i][j] = 1
        else: g2[j][i] = 1
    order = sorted(range(len(tris)), key=lambda idx: -e3_scores[idx])
    chosen = set()
    e3_mask = [0]*len(tris)
    for idx in order:
        if e3_scores[idx] < 0.45:
            continue
        a, b, c = tris[idx]
        if (g2[a][b] and g2[a][c]) or (g2[b][a] and g2[b][c]) or (g2[c][a] and g2[c][b]):
            continue
        ok = True
        for d in range(m):
            if d in (a, b, c): continue
            if (tuple(sorted((a,b,d))) in chosen and
                tuple(sorted((a,c,d))) in chosen and
                tuple(sorted((b,c,d))) in chosen):
                ok = False; break
        if ok:
            chosen.add((a, b, c))
            e3_mask[idx] = 1
    return e3_mask, g2

best_margin = float("inf")
best_witness = None
checked_count = 0

for m in MS:
    if time.perf_counter() - t0 > TIME_BUDGET * 0.85:
        break
    tris = [(a, b, c) for a in range(m) for b in range(a+1, m) for c in range(b+1, m)]
    T_len = len(tris)
    t_map = {t: i for i, t in enumerate(tris)}
    t_i = torch.tensor([t[0] for t in tris], dtype=torch.long, device=device)
    t_j = torch.tensor([t[1] for t in tris], dtype=torch.long, device=device)
    t_k = torch.tensor([t[2] for t in tris], dtype=torch.long, device=device)
    pairs = [(a, b) for a in range(m) for b in range(a+1, m)]
    P_len = len(pairs)
    p_i = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
    p_j = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)

    # K4 incidence for fast discrete flips
    t_k4 = torch.zeros(T_len, max(1, m - 3), 3, dtype=torch.long, device=device)
    if m >= 4:
        for ti, (a, b, c) in enumerate(tris):
            row = 0
            for d_v in range(m):
                if d_v in (a, b, c): continue
                t_k4[ti, row, 0] = t_map[tuple(sorted((a, b, d_v)))]
                t_k4[ti, row, 1] = t_map[tuple(sorted((a, c, d_v)))]
                t_k4[ti, row, 2] = t_map[tuple(sorted((b, c, d_v)))]
                row += 1

    # Precompute vectorized index maps for fast (2,1) arc scattering into T[m,m,m]
    diag_p_i = torch.cat([p_i, p_j])
    diag_p_j = torch.cat([p_j, p_i])

    # --- PHASE 1: Differentiable continuous attack (if conjecture_margin is autograd-differentiable) ---
    n_cont = 16 if m <= 8 else 8
    try:
        # Parameterize symmetric T via triple logits + (2,1) pair logits + x logits
        e3_log = torch.randn(n_cont, T_len, device=device, dtype=torch.float64) * 0.8
        g2_log = torch.randn(n_cont, P_len, 3, device=device, dtype=torch.float64) * 0.8
        x_log = torch.randn(n_cont, m, device=device, dtype=torch.float64) * 0.3
        # Warm-start first 2 continuous trajectories near Turan 3-part cyclic blow-up
        if n_cont >= 2 and m >= 3:
            c3 = [i % 3 for i in range(m)]
            for idx_t, (a, bb, c) in enumerate(tris):
                ca, cb, cc = c3[a], c3[bb], c3[c]
                is_tur = (len({ca, cb, cc}) == 3) or (ca == cb and (ca + 1) % 3 == cc) or (ca == cc and (ca + 1) % 3 == cb) or (cb == cc and (cb + 1) % 3 == ca)
                e3_log[0, idx_t] = 2.5 if is_tur else -2.5
                e3_log[1, idx_t] = (2.0 if is_tur else -2.0) + 0.4 * float(torch.randn(()).item())
            for idx_p, (a, bb) in enumerate(pairs):
                ca, cb = c3[a], c3[bb]
                if (ca + 1) % 3 == cb:
                    g2_log[0, idx_p] = torch.tensor([-2.0, 2.5, -2.0], device=device, dtype=torch.float64)
                    g2_log[1, idx_p] = torch.tensor([-1.5, 2.0, -1.5], device=device, dtype=torch.float64)
                elif (cb + 1) % 3 == ca:
                    g2_log[0, idx_p] = torch.tensor([-2.0, -2.0, 2.5], device=device, dtype=torch.float64)
                    g2_log[1, idx_p] = torch.tensor([-1.5, -1.5, 2.0], device=device, dtype=torch.float64)
                else:
                    g2_log[0, idx_p] = torch.tensor([2.5, -2.0, -2.0], device=device, dtype=torch.float64)
                    g2_log[1, idx_p] = torch.tensor([2.0, -1.5, -1.5], device=device, dtype=torch.float64)
            x_log[0] = 0.0
            x_log[1] = torch.randn(m, device=device, dtype=torch.float64) * 0.15
        e3_log.requires_grad_(True); g2_log.requires_grad_(True); x_log.requires_grad_(True)
        opt = torch.optim.Adam([e3_log, g2_log, x_log], lr=0.12)
        quads = [(a, b, c, d_v) for a in range(m) for b in range(a+1, m) for c in range(b+1, m) for d_v in range(c+1, m)]
        q_idx = torch.tensor([[t_map[(a,b,c)], t_map[(a,b,d_v)], t_map[(a,c,d_v)], t_map[(b,c,d_v)]] for a,b,c,d_v in quads], dtype=torch.long, device=device) if quads else None

        steps_c = 50 if m <= 8 else 30
        for st in range(steps_c):
            pen_w = 2.0 + 30.0 * (st / max(1, steps_c)) ** 2
            e3_p = torch.sigmoid(e3_log * (1.0 + 2.0 * st / steps_c))
            g2_p = torch.softmax(g2_log * (1.0 + 2.0 * st / steps_c), dim=-1)  # [B, P, 3]: none, i->j, j->i
            xs = torch.softmax(x_log, dim=-1)
            total_loss = torch.tensor(0.0, device=device, dtype=torch.float64)
            for b in range(n_cont):
                Tb = torch.zeros((m, m, m), device=device, dtype=torch.float64)
                ev = e3_p[b]
                Tb[t_i, t_j, t_k] = ev; Tb[t_i, t_k, t_j] = ev
                Tb[t_j, t_i, t_k] = ev; Tb[t_j, t_k, t_i] = ev
                Tb[t_k, t_i, t_j] = ev; Tb[t_k, t_j, t_i] = ev
                g_fwd = g2_p[b, :, 1]; g_bwd = g2_p[b, :, 2]
                Tb[p_i, p_i, p_j] = g_fwd; Tb[p_i, p_j, p_i] = g_fwd; Tb[p_j, p_i, p_i] = g_fwd
                Tb[p_j, p_j, p_i] = g_bwd; Tb[p_j, p_i, p_j] = g_bwd; Tb[p_i, p_j, p_j] = g_bwd
                xb = xs[b]
                Wb = torch.einsum("ijk,k->ij", Tb, xb)
                degb = Wb @ xb
                db = (degb * xb).sum()
                mg = ops.as_scalar(conjecture_margin(Tb, xb, Wb, db, ops))
                # K4 penalty + out-star penalty
                k4_p = (ev[q_idx].prod(dim=-1)).sum() if q_idx is not None else 0.0
                # Out-star penalty via Tb diagonal
                Gmat = torch.zeros((m, m), device=device, dtype=torch.float64)
                Gmat[p_i, p_j] = g_fwd; Gmat[p_j, p_i] = g_bwd
                os_p = (ev * (Gmat[t_i, t_j]*Gmat[t_i, t_k] + Gmat[t_j, t_i]*Gmat[t_j, t_k] + Gmat[t_k, t_i]*Gmat[t_k, t_j])).sum()
                reg_p = ((degb - db) ** 2 * xb).sum() * (50.0 if REQUIRE_REGULAR else 0.0)
                total_loss = total_loss + mg + pen_w * (k4_p + os_p) + reg_p
            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            opt.step()

        with torch.no_grad():
            e3_np = torch.sigmoid(e3_log * 3.0).cpu().tolist()
            g2_np = torch.softmax(g2_log * 3.0, dim=-1).cpu().tolist()
            x_np = torch.softmax(x_log, dim=-1).cpu().tolist()
        for b in range(n_cont):
            g2_sc = [[0.0]*m for _ in range(m)]
            for idx, (a, bb) in enumerate(pairs):
                g2_sc[a][bb] = g2_np[b][idx][1]
                g2_sc[bb][a] = g2_np[b][idx][2]
            e3_m, g2_m = repair_hg_cpu(m, e3_np[b], g2_sc, tris)
            mg, dens, dspr = eval_single_blowup(m, e3_m, g2_m, x_np[b], tris)
            checked_count += 1
            if (not REQUIRE_REGULAR or dspr <= REGULAR_TOL) and mg < best_margin:
                best_margin = mg
                best_witness = {
                    "m": m,
                    "triples": [list(tris[i]) for i in range(T_len) if e3_m[i]],
                    "arcs": [[i, j] for i in range(m) for j in range(m) if i != j and g2_m[i][j]],
                    "rec": [0]*m,
                    "weights": [round(float(v), 6) for v in x_np[b]],
                    "density": dens,
                    "deg_spread": dspr,
                    "margin": mg,
                    "phase": "continuous_repaired",
                }
    except Exception as exc:
        print(f"Phase 1 skipped on m={m}: {exc}")

    # --- PHASE 2: Discrete Parallel-Tempering exact K_4^3-free search (works for ANY conjecture!) ---
    B = 48 if m <= 9 else 24
    H = torch.zeros(B, T_len, dtype=torch.bool, device=device)
    G = torch.zeros(B, m, m, dtype=torch.bool, device=device)
    # Seed 2/3 with random maximal K4-free (H, G) and 1/3 warm-started on Turan / Brown 5/9 blow-ups!
    perm_t = torch.argsort(torch.rand(B, T_len, device=device), dim=-1)
    g_prob = torch.linspace(0.0, 0.85, B, device=device).unsqueeze(1)
    rand_p = torch.rand(B, P_len, device=device)
    rand_d = torch.rand(B, P_len, device=device) > 0.5
    has_arc = rand_p < g_prob
    for pi, (a, bb) in enumerate(pairs):
        G[:, a, bb] = has_arc[:, pi] & rand_d[:, pi]
        G[:, bb, a] = has_arc[:, pi] & (~rand_d[:, pi])
    b_idx = torch.arange(B, device=device)
    for step in range(T_len):
        ti = perm_t[:, step]
        a, bb, c = t_i[ti], t_j[ti], t_k[ti]
        os_bad = (G[b_idx, a, bb] & G[b_idx, a, c]) | (G[b_idx, bb, a] & G[b_idx, bb, c]) | (G[b_idx, c, a] & G[b_idx, c, bb])
        if m >= 4:
            nbr = t_k4[ti]
            k4_bad = H.gather(1, nbr.reshape(B, -1)).reshape(B, m - 3, 3).all(dim=-1).any(dim=-1)
        else:
            k4_bad = torch.zeros(B, dtype=torch.bool, device=device)
        H[b_idx, ti] = (~os_bad) & (~k4_bad)

    # Inject exact Turan-3 blow-up (chains 0..B//6-1) and Brown-6 blow-up (chains B//6..B//3-1, when m>=6)
    n_tur = max(2, B // 6)
    c3 = [i % 3 for i in range(m)]
    h_tur = torch.tensor(
        [
            (len({c3[a], c3[bb], c3[c]}) == 3)
            or (c3[a] == c3[bb] and (c3[a] + 1) % 3 == c3[c])
            or (c3[a] == c3[c] and (c3[a] + 1) % 3 == c3[bb])
            or (c3[bb] == c3[c] and (c3[bb] + 1) % 3 == c3[a])
            for a, bb, c in tris
        ],
        dtype=torch.bool,
        device=device,
    )
    g_tur = torch.zeros((m, m), dtype=torch.bool, device=device)
    for a in range(m):
        for bb in range(m):
            if a != bb and (c3[a] + 1) % 3 == c3[bb]:
                g_tur[a, bb] = True
    for bi in range(n_tur):
        H[bi] = h_tur
        G[bi] = g_tur

    if m >= 6:
        adj_b6 = [[0] * 6 for _ in range(6)]
        for u, v in [(0, 2), (0, 3), (1, 3), (2, 1), (3, 4), (3, 5), (2, 5), (4, 2), (5, 1), (5, 0), (4, 0), (1, 4)]:
            adj_b6[u][v] = 1
        b6_tris = set()
        for ii in range(6):
            for jj in range(ii + 1, 6):
                for kk in range(jj + 1, 6):
                    od = [adj_b6[ii][jj] + adj_b6[ii][kk], adj_b6[jj][ii] + adj_b6[jj][kk], adj_b6[kk][ii] + adj_b6[kk][jj]]
                    id_ = [adj_b6[jj][ii] + adj_b6[kk][ii], adj_b6[ii][jj] + adj_b6[kk][jj], adj_b6[ii][kk] + adj_b6[jj][kk]]
                    na = sum(od)
                    if (na == 3 and max(od) == 1) or (na == 2 and max(id_) == 2) or (na == 2 and max(od) == 1 and max(id_) == 1):
                        b6_tris.add((ii, jj, kk))
        c6 = [i % 6 for i in range(m)]
        h_br = torch.tensor(
            [
                (len({c6[a], c6[bb], c6[c]}) == 3 and tuple(sorted((c6[a], c6[bb], c6[c]))) in b6_tris)
                or (c6[a] == c6[bb] and c6[a] != c6[c] and bool(adj_b6[c6[a]][c6[c]]))
                or (c6[a] == c6[c] and c6[a] != c6[bb] and bool(adj_b6[c6[a]][c6[bb]]))
                or (c6[bb] == c6[c] and c6[bb] != c6[a] and bool(adj_b6[c6[bb]][c6[a]]))
                for a, bb, c in tris
            ],
            dtype=torch.bool,
            device=device,
        )
        g_br = torch.zeros((m, m), dtype=torch.bool, device=device)
        for a in range(m):
            for bb in range(m):
                if a != bb and adj_b6[c6[a]][c6[bb]]:
                    g_br[a, bb] = True
        for bi in range(n_tur, min(B, 2 * n_tur)):
            H[bi] = h_br
            G[bi] = g_br

    X = torch.full((B, m), 1.0 / m, device=device, dtype=torch.float64)
    if not REQUIRE_REGULAR:
        # Keep index 0 (Turan) and index n_tur (Brown) exact uniform; perturb other chains!
        noise_x = torch.softmax(torch.randn(B, m, device=device, dtype=torch.float64) * 0.6, dim=-1)
        X[1:n_tur] = torch.softmax(torch.randn(n_tur - 1, m, device=device, dtype=torch.float64) * 0.25, dim=-1)
        if m >= 6 and 2 * n_tur <= B:
            X[n_tur + 1 : 2 * n_tur] = torch.softmax(torch.randn(n_tur - 1, m, device=device, dtype=torch.float64) * 0.25, dim=-1)
        X[B // 2 :] = noise_x[B // 2 :]

    def eval_pop(Hb, Gb, Xb):
        mgs = torch.empty(B, device=device, dtype=torch.float64)
        dsprs = torch.empty(B, device=device, dtype=torch.float64)
        denss = torch.empty(B, device=device, dtype=torch.float64)
        Hf = Hb.to(torch.float64)
        Gf = Gb.to(torch.float64)
        # Vectorized batch construction of T_all[B, m, m, m] -> massive speedup over Python loop!
        T_all = torch.zeros((B, m, m, m), device=device, dtype=torch.float64)
        T_all[:, t_i, t_j, t_k] = Hf; T_all[:, t_i, t_k, t_j] = Hf
        T_all[:, t_j, t_i, t_k] = Hf; T_all[:, t_j, t_k, t_i] = Hf
        T_all[:, t_k, t_i, t_j] = Hf; T_all[:, t_k, t_j, t_i] = Hf
        g_vals = Gf[:, diag_p_i, diag_p_j]
        T_all[:, diag_p_i, diag_p_i, diag_p_j] = g_vals
        T_all[:, diag_p_i, diag_p_j, diag_p_i] = g_vals
        T_all[:, diag_p_j, diag_p_i, diag_p_i] = g_vals
        W_all = torch.einsum("bijk,bk->bij", T_all, Xb)
        deg_all = torch.einsum("bij,bj->bi", W_all, Xb)
        denss = (deg_all * Xb).sum(dim=-1)
        for bi in range(B):
            xb = Xb[bi]
            degb = deg_all[bi]
            active = xb > 1e-6
            dsprs[bi] = (degb[active].max() - degb[active].min()) if active.any() else 0.0
            mgs[bi] = ops.as_scalar(conjecture_margin(T_all[bi], xb, W_all[bi], denss[bi], ops))
        return mgs, denss, dsprs

    with torch.no_grad():
        cur_mg, cur_d, cur_sp = eval_pop(H, G, X)
        # Record initial warm-start / random evaluation BEFORE SA moves!
        valid_mask0 = (cur_sp <= REGULAR_TOL) if REQUIRE_REGULAR else torch.ones(B, dtype=torch.bool, device=device)
        if valid_mask0.any():
            cand0 = torch.where(valid_mask0, cur_mg, torch.full_like(cur_mg, 1e9))
            min_i0 = int(torch.argmin(cand0).item())
            mv0 = float(cand0[min_i0].item())
            if mv0 < best_margin:
                best_margin = mv0
                h_row = H[min_i0].cpu().tolist()
                g_mat = G[min_i0].cpu().int().tolist()
                x_row = X[min_i0].cpu().tolist()
                best_witness = {
                    "m": m,
                    "triples": [list(tris[i]) for i in range(T_len) if h_row[i]],
                    "arcs": [[i, j] for i in range(m) for j in range(m) if i != j and g_mat[i][j]],
                    "rec": [0]*m,
                    "weights": [round(float(v), 6) for v in x_row],
                    "density": float(cur_d[min_i0].item()),
                    "deg_spread": float(cur_sp[min_i0].item()),
                    "margin": mv0,
                    "phase": "warm_start",
                }
        cur_obj = cur_mg + (20.0 * cur_sp if REQUIRE_REGULAR else 0.0)
        temps = torch.logspace(-3.8, -1.2, B, device=device, dtype=torch.float64)
        n_sa = 120 if m <= 9 else 70
        for rnd in range(n_sa):
            if time.perf_counter() - t0 > TIME_BUDGET * 0.90:
                break
            H_new, G_new, X_new = H.clone(), G.clone(), X.clone()
            mode = rnd % 3
            if mode == 0:
                ti = torch.randint(0, T_len, (B,), device=device)
                a, bb, c = t_i[ti], t_j[ti], t_k[ti]
                cur_val = H[b_idx, ti]
                os_bad = (G[b_idx, a, bb] & G[b_idx, a, c]) | (G[b_idx, bb, a] & G[b_idx, bb, c]) | (G[b_idx, c, a] & G[b_idx, c, bb])
                if m >= 4:
                    k4_bad = H.gather(1, t_k4[ti].reshape(B, -1)).reshape(B, m - 3, 3).all(dim=-1).any(dim=-1)
                else:
                    k4_bad = torch.zeros(B, dtype=torch.bool, device=device)
                legal = cur_val | ((~os_bad) & (~k4_bad))
                H_new[b_idx, ti] = torch.where(legal, ~cur_val, cur_val)
            elif mode == 1:
                pi = torch.randint(0, P_len, (B,), device=device)
                a, bb = p_i[pi], p_j[pi]
                st = torch.randint(0, 3, (B,), device=device)
                G_new[b_idx, a, bb] = (st == 1)
                G_new[b_idx, bb, a] = (st == 2)
                os_all = (
                    (G_new[:, t_i, t_j] & G_new[:, t_i, t_k]) |
                    (G_new[:, t_j, t_i] & G_new[:, t_j, t_k]) |
                    (G_new[:, t_k, t_i] & G_new[:, t_k, t_j])
                )
                legal = ~(H & os_all).any(dim=-1)
            else:
                # Perturb vertex weights x in simplex
                noise = torch.randn(B, m, device=device, dtype=torch.float64) * 0.15
                X_new = torch.softmax(torch.log(torch.clamp(X, min=1e-6)) + noise, dim=-1)
                legal = torch.ones(B, dtype=torch.bool, device=device)

            new_mg, new_d, new_sp = eval_pop(H_new, G_new, X_new)
            new_obj = new_mg + (20.0 * new_sp if REQUIRE_REGULAR else 0.0)
            diff = new_obj - cur_obj  # minimize!
            acc = legal & ((diff <= 0) | (torch.rand(B, device=device, dtype=torch.float64) < torch.exp(torch.clamp(-diff / temps, min=-40.0))))
            H[acc] = H_new[acc]; G[acc] = G_new[acc]; X[acc] = X_new[acc]
            cur_mg[acc] = new_mg[acc]; cur_d[acc] = new_d[acc]; cur_sp[acc] = new_sp[acc]; cur_obj[acc] = new_obj[acc]
            checked_count += B

            # Record any verified improvement
            valid_mask = (cur_sp <= REGULAR_TOL) if REQUIRE_REGULAR else torch.ones(B, dtype=torch.bool, device=device)
            if valid_mask.any():
                cand_vals = torch.where(valid_mask, cur_mg, torch.full_like(cur_mg, 1e9))
                min_i = int(torch.argmin(cand_vals).item())
                mv = float(cand_vals[min_i].item())
                if mv < best_margin:
                    best_margin = mv
                    h_row = H[min_i].cpu().tolist()
                    g_mat = G[min_i].cpu().int().tolist()
                    x_row = X[min_i].cpu().tolist()
                    best_witness = {
                        "m": m,
                        "triples": [list(tris[i]) for i in range(T_len) if h_row[i]],
                        "arcs": [[i, j] for i in range(m) for j in range(m) if i != j and g_mat[i][j]],
                        "rec": [0]*m,
                        "weights": [round(float(v), 6) for v in x_row],
                        "density": float(cur_d[min_i].item()),
                        "deg_spread": float(cur_sp[min_i].item()),
                        "margin": mv,
                        "phase": "discrete_pt",
                    }
            if best_margin < -1e-4:
                break
    print(f"m={m:2d} | best_margin={best_margin:+.8f} checked={checked_count} [{time.perf_counter()-t0:.1f}s]")
    if best_margin < -1e-4:
        break

if not math.isfinite(best_margin):
    best_margin = 0.0

print("ADVERSARY_JSON:" + json.dumps({"min_margin": best_margin, "checked": checked_count, "witness": best_witness}))
# RSI_RESULT requires a strictly positive val_loss
val_loss = round(max(1e-6, 1.0 + best_margin if best_margin > -0.999 else 1e-6), 9)
print("RSI_RESULT:" + json.dumps({"val_loss": val_loss, "min_margin": round(best_margin, 9)}))
'''


class ModalAdversary:
    """Dispatches adversarial refutation runs against candidate conjectures on Modal GPUs."""

    def __init__(self, client: ModalClient | None = None, repo_root: str | Path | None = None):
        self.client = client if client is not None else load_modal_client(repo_root=repo_root)

    def build_script(
        self,
        conjecture_code: str,
        *,
        require_regular: bool = False,
        regular_tol: float = 5e-3,
        ms: tuple[int, ...] = (6, 7, 8, 9, 10, 12),
        time_budget_sec: int = 45,
        seed: int = 2026,
    ) -> str:
        script = _GPU_HARNESS_TEMPLATE
        script = script.replace("__CONJECTURE_CODE__", conjecture_code.strip())
        script = script.replace("__REQUIRE_REGULAR__", "True" if require_regular else "False")
        script = script.replace("__REGULAR_TOL__", repr(float(regular_tol)))
        script = script.replace("__MS__", repr(list(ms)))
        script = script.replace("__TIME_BUDGET__", repr(int(time_budget_sec)))
        script = script.replace("__SEED__", repr(int(seed)))
        return script

    def attack(
        self,
        conjecture_code: str,
        *,
        require_regular: bool = False,
        regular_tol: float = 5e-3,
        ms: tuple[int, ...] = (6, 7, 8, 9, 10, 12),
        gpu: str = "A100",
        time_budget_sec: int = 45,
        seed: int = 2026,
        margin_tol: float = 1e-5,
    ) -> RefutationResult:
        if not self.client.enabled:
            return RefutationResult(
                ok=False,
                survived=False,
                min_margin=float("nan"),
                counterexample=None,
                gpu_name="none",
                gpu_seconds=0.0,
                logs="",
                error="Modal client not configured (set RSI_MODAL_BASE_URL and RSI_MODAL_SHARED_SECRET or add .env).",
            )
        script = self.build_script(
            conjecture_code,
            require_regular=require_regular,
            regular_tol=regular_tol,
            ms=ms,
            time_budget_sec=time_budget_sec,
            seed=seed,
        )
        res = self.client.run(
            "autoresearch",
            {"code": script, "time_budget_sec": max(30, int(time_budget_sec) + 20), "seed": int(seed)},
            gpu=gpu,
        )
        logs = str(res.get("logs") or "")
        gpu_name = str(res.get("gpu_name") or gpu)
        gpu_sec = float(res.get("gpu_seconds") or 0.0)
        if not res.get("ok"):
            return RefutationResult(
                ok=False,
                survived=False,
                min_margin=float("nan"),
                counterexample=None,
                gpu_name=gpu_name,
                gpu_seconds=gpu_sec,
                logs=logs,
                error=str(res.get("error") or "Modal GPU run failed"),
            )

        parsed = None
        for line in logs.splitlines():
            if line.startswith("ADVERSARY_JSON:"):
                parsed = json.loads(line.split("ADVERSARY_JSON:", 1)[1])
        if parsed is None:
            return RefutationResult(
                ok=False,
                survived=False,
                min_margin=float("nan"),
                counterexample=None,
                gpu_name=gpu_name,
                gpu_seconds=gpu_sec,
                logs=logs,
                error="Missing ADVERSARY_JSON output line from GPU adversary",
            )

        min_margin = float(parsed["min_margin"])
        witness = parsed.get("witness")
        # Independent CPU K_4^3-freeness verification of any refuting witness!
        if witness is not None and min_margin < -margin_tol:
            ok_v, msg_v, exact_dens = verify_k4_free_blowup(
                int(witness["m"]),
                witness["triples"],
                witness["arcs"],
                witness.get("rec") or [0] * int(witness["m"]),
                witness["weights"],
            )
            if not ok_v:
                return RefutationResult(
                    ok=False,
                    survived=False,
                    min_margin=min_margin,
                    counterexample=None,
                    gpu_name=gpu_name,
                    gpu_seconds=gpu_sec,
                    logs=logs,
                    error=f"GPU witness failed independent CPU K_4^3-free check: {msg_v}",
                )
            witness["density"] = exact_dens
            return RefutationResult(
                ok=True,
                survived=False,
                min_margin=min_margin,
                counterexample=witness,
                gpu_name=gpu_name,
                gpu_seconds=gpu_sec,
                logs=logs,
            )

        return RefutationResult(
            ok=True,
            survived=True,
            min_margin=min_margin,
            counterexample=None,
            gpu_name=gpu_name,
            gpu_seconds=gpu_sec,
            logs=logs,
        )
