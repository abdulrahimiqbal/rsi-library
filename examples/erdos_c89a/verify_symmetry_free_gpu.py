#!/usr/bin/env python3
"""Independent Exact Verifier C (100% Symmetry-Free Full 3,840-Row 12-Prime CRT + Check Prime on CUDA).

Evaluates the exact monochromatic K_4 integer numerator over EVERY SINGLE ONE of the N rows
literally (zero automorphism or symmetry assumptions) modulo 12 primes below 2^17
(product > 2.55e61 >> max possible numerator 2.89e50 for N=3840, D=2^20), plus an independent
13th check prime.

Exact integer proof for IEEE-754 float64 matmul:
  Every prime p <= 131071, and every vertex has K <= 2048 nonzero neighbors.
  Each matmul inner product satisfies K * (p - 1)^2 <= 2048 * 131070^2 = 3.52e13 < 2^45 << 2^53.
  Every intermediate matrix product is explicitly asserted integral via torch.equal(X, torch.floor(X)).
"""
from __future__ import annotations

from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True


def crt_combine(residues: list[int], moduli: list[int]) -> tuple[int, int]:
    x, M = 0, 1
    for r, m in zip(residues, moduli):
        x += M * (((r - x) % m) * pow(M % m, -1, m) % m)
        M *= m
    return x, M


def build_all_nbrs(M_int: torch.Tensor, N: int, device: str) -> torch.Tensor:
    idx_list = [torch.nonzero(M_int[i] > 0, as_tuple=True)[0] for i in range(N)]
    Kmax = ((max(t.numel() for t in idx_list) + 15) // 16) * 16
    idx = torch.full((N, Kmax), N, dtype=torch.long, device=device)
    for i in range(N):
        idx[i, : idx_list[i].numel()] = idx_list[i]
    return idx


def count_all_rows_mod_p(M_int: torch.Tensor, idx_tbl: torch.Tensor, N: int, p: int, bs: int = 24) -> int:
    device = M_int.device
    pf = float(p)
    M_pad = torch.zeros((N + 1, N + 1), dtype=torch.float64, device=device)
    M_pad[:N, :N] = (M_int % p).to(torch.float64)
    total_mod = 0
    for i0 in range(0, N, bs):
        i1 = min(N, i0 + bs)
        rows_b = torch.arange(i0, i1, device=device)
        nb = idx_tbl[i0:i1]
        ai = M_pad[rows_b.unsqueeze(1), nb]
        A_sub = M_pad[nb.unsqueeze(2), nb.unsqueeze(1)]
        Q = torch.remainder(A_sub * ai.unsqueeze(1), pf)
        R_sub = torch.bmm(Q, A_sub)
        assert torch.equal(R_sub, torch.floor(R_sub)), "Non-integer float64 matmul detected!"
        R_mod = torch.remainder(R_sub, pf)
        S = (R_mod * Q).sum(dim=2)
        assert torch.equal(S, torch.floor(S)), "Non-integer S detected!"
        S_mod = torch.remainder(S, pf)
        row_s = (ai * S_mod).sum(dim=1)
        assert torch.equal(row_s, torch.floor(row_s)), "Non-integer row_s detected!"
        row_mod = torch.remainder(row_s, pf)
        for v in row_mod.to(torch.int64).tolist():
            total_mod = (total_mod + v) % p
    return total_mod


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: verify_symmetry_free_gpu.py <witness.json[.gz]>", file=sys.stderr)
        sys.exit(2)
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    w_path = Path(sys.argv[1])
    raw = w_path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    data = json.loads(gzip.decompress(raw) if w_path.suffix == ".gz" else raw)
    assert data.get("schema") == "rational-step-graphon-v1"
    weights = data["block_weights"]
    D = int(data["edge_probability_denominator"])
    R_mat = np.array(data["red_probability_numerators"], dtype=np.int64)
    N = R_mat.shape[0]
    assert len(weights) == N and all(int(w) == 1 for w in weights)
    assert R_mat.shape == (N, N) and np.array_equal(R_mat, R_mat.T)
    assert R_mat.min() >= 0 and R_mat.max() <= D
    B_mat = D - R_mat

    primes: list[int] = []
    cand = 131071
    while len(primes) < 13:
        if is_prime(cand):
            primes.append(cand)
        cand -= 2
    crt_primes, chk_prime = primes[:12], primes[12]

    R_t = torch.from_numpy(R_mat).to(device)
    B_t = torch.from_numpy(B_mat).to(device)
    idx_R = build_all_nbrs(R_t, N, device)
    idx_B = build_all_nbrs(B_t, N, device)
    assert max(idx_R.shape[1], idx_B.shape[1]) * ((crt_primes[0] - 1) ** 2) < (1 << 52)

    red_res, blue_res = [], []
    for idx_p, p in enumerate(primes):
        tp = time.perf_counter()
        rr = count_all_rows_mod_p(R_t, idx_R, N, p)
        br = count_all_rows_mod_p(B_t, idx_B, N, p)
        red_res.append(rr)
        blue_res.append(br)
        print(f"Prime {idx_p+1:2d}/13 (p={p}): red={rr}, blue={br} ({time.perf_counter()-tp:.2f}s)", flush=True)

    red_num, M_prod = crt_combine(red_res[:12], crt_primes)
    blue_num, _ = crt_combine(blue_res[:12], crt_primes)
    assert red_num % chk_prime == red_res[12]
    assert blue_num % chk_prime == blue_res[12]
    raw_den = (N ** 4) * (D ** 6)
    assert M_prod > raw_den

    tot_num = red_num + blue_num
    frac = Fraction(tot_num, raw_den)
    dec20 = f"{frac.numerator * 10**20 // frac.denominator:020d}"
    print(f"\nSHA-256      : {sha256}")
    print(f"Red raw      : {red_num}")
    print(f"Blue raw     : {blue_num}")
    print(f"Total raw    : {tot_num} / {raw_den}")
    print(f"Reduced frac : {frac.numerator} / {frac.denominator}")
    print(f"Exact decimal: 0.{dec20} (floor at 10^-20)")
    print(f"Elapsed      : {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
