#!/usr/bin/env python3
"""Independent Zero-Float Exact Rational Verifier B (Multi-Prime Modular CRT).

Written completely independently from verify_int128.{c,py}:
computes exact monochromatic K_4 numerators modulo 8 independent primes below 3.2e7
(product > 5.7e59 >> max possible numerator 2.9e50 for N=3840, D=2^20), reconstructs
the exact big integer via Chinese Remainder Theorem, and cross-checks against a 9th
independent check prime before reducing with Python's Fraction.
"""
from __future__ import annotations

import array
import ctypes
from fractions import Fraction
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent

# 8 CRT primes < 3.2e7 (product = 5.79e59 > 10^9 * max_num) + 1 independent check prime
CRT_PRIMES = [
    31999939,
    31999927,
    31999921,
    31999909,
    31999907,
    31999901,
    31999883,
    31999853,
]
CHECK_PRIME = 31999837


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
    x = 0
    M = 1
    for r, m in zip(residues, moduli):
        inv = pow(M % m, -1, m)
        t = ((r - x) % m) * inv % m
        x += M * t
        M *= m
    return x, M


def compile_kernel() -> ctypes.CDLL:
    src = HERE / "verify_crt.c"
    so = HERE / "libverify_crt.so"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.check_call(
            ["cc", "-O3", "-mcpu=native", "-pthread", "-shared", "-fPIC", str(src), "-o", str(so)]
        )
    lib = ctypes.CDLL(str(so))
    lib.verify_generators_c.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.verify_generators_c.restype = ctypes.c_int
    lib.exact_k4_mod_prime.argtypes = [
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.exact_k4_mod_prime.restype = ctypes.c_int
    return lib


def verify_and_compute(
    witness_path: Path,
    automorphisms_path: Path | None = None,
    threads: int | None = None,
) -> dict:
    for p in CRT_PRIMES + [CHECK_PRIME]:
        assert is_prime(p) and p < 32_000_000

    t0 = time.perf_counter()
    raw_bytes = witness_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(gzip.decompress(raw_bytes) if witness_path.suffix == ".gz" else raw_bytes)

    if data.get("schema") != "rational-step-graphon-v1":
        raise ValueError(f"Unsupported schema: {data.get('schema')!r}")
    weights = data["block_weights"]
    D = int(data["edge_probability_denominator"])
    rows = data["red_probability_numerators"]
    N = len(rows)
    if len(weights) != N or any(int(w) != 1 for w in weights):
        raise ValueError("verify_crt requires equal unit block_weights=1")
    if not (1 <= N <= 4096) or D <= 0:
        raise ValueError(f"Invalid N={N} or D={D}")

    # Verify CRT dynamic range strictly exceeds max possible numerator N^4 * D^6
    max_possible = (N ** 4) * (D ** 6)
    M_prod = 1
    for p in CRT_PRIMES:
        M_prod *= p
    if M_prod <= max_possible:
        raise ValueError(f"CRT modulus product {M_prod} <= max_possible {max_possible}")

    R_raw = array.array("I", [0]) * (N * N)
    for i in range(N):
        row = rows[i]
        if len(row) != N:
            raise ValueError(f"Row {i} length != {N}")
        off = i * N
        for j, val in enumerate(row):
            if not isinstance(val, int) or isinstance(val, bool) or val < 0 or val > D:
                raise ValueError(f"Entry out of bounds at ({i},{j}): {val!r}")
            R_raw[off + j] = val
    for i in range(N):
        off_i = i * N
        for j in range(i + 1, N):
            if R_raw[off_i + j] != R_raw[j * N + i]:
                raise ValueError(f"Matrix asymmetry at ({i},{j})")

    lib = compile_kernel()
    if automorphisms_path is not None:
        gens = json.loads(automorphisms_path.read_text())
        gens_flat = array.array("i")
        for gi, g in enumerate(gens):
            if len(g) != N or sorted(g) != list(range(N)):
                raise ValueError(f"Generator {gi} invalid permutation")
            gens_flat.extend(g)
        rc_sym = lib.verify_generators_c(N, R_raw.buffer_info()[0], len(gens), gens_flat.buffer_info()[0])
        if rc_sym != 0:
            raise ValueError(f"Generator {-rc_sym - 1} breaks symmetry")
        seen = [-1] * N
        reps_list, mults_list = [], []
        for v in range(N):
            if seen[v] != -1:
                continue
            oid = len(reps_list)
            q = [v]
            seen[v] = oid
            head = 0
            while head < len(q):
                u = q[head]
                head += 1
                for g in gens:
                    w = g[u]
                    if seen[w] == -1:
                        seen[w] = oid
                        q.append(w)
            reps_list.append(v)
            mults_list.append(len(q))
        assert sum(mults_list) == N
    else:
        reps_list = list(range(N))
        mults_list = [1] * N

    n_threads = threads or os.cpu_count() or 4
    reps_arr = array.array("i", reps_list)

    def eval_color_crt(is_red: bool) -> tuple[int, list[int], int]:
        residues = []
        all_primes = CRT_PRIMES + [CHECK_PRIME]
        for p in all_primes:
            A_mod = array.array("I", (v % p if is_red else (D - v) % p for v in R_raw))
            mults_mod = array.array("I", (m % p for m in mults_list))
            out = ctypes.c_uint64(0)
            rc = lib.exact_k4_mod_prime(
                N,
                p,
                A_mod.buffer_info()[0],
                len(reps_list),
                reps_arr.buffer_info()[0],
                mults_mod.buffer_info()[0],
                n_threads,
                ctypes.byref(out),
            )
            if rc != 0:
                raise RuntimeError(f"exact_k4_mod_prime failed for p={p}, rc={rc}")
            residues.append(int(out.value))
        crt_val, _ = crt_combine(residues[:-1], CRT_PRIMES)
        chk_res = residues[-1]
        if crt_val % CHECK_PRIME != chk_res:
            raise RuntimeError(f"CRT check prime mismatch: {crt_val % CHECK_PRIME} != {chk_res}")
        return crt_val, residues[:-1], chk_res

    red_num, red_res, red_chk = eval_color_crt(True)
    blue_num, blue_res, blue_chk = eval_color_crt(False)
    total_num = red_num + blue_num
    denom = max_possible
    frac = Fraction(total_num, denom)
    elapsed = time.perf_counter() - t0
    return {
        "checker": "verify_crt (zero-float 8-prime CRT + check prime)",
        "file": str(witness_path),
        "sha256": sha256,
        "N": N,
        "D": D,
        "n_vertex_orbits": len(reps_list),
        "symmetry_used": automorphisms_path is not None,
        "primes": CRT_PRIMES,
        "check_prime": CHECK_PRIME,
        "red_residues": red_res,
        "red_check_residue": red_chk,
        "blue_residues": blue_res,
        "blue_check_residue": blue_chk,
        "red_num": red_num,
        "blue_num": blue_num,
        "total_num": total_num,
        "raw_denom": denom,
        "reduced_num": frac.numerator,
        "reduced_den": frac.denominator,
        "decimal_20": f"{frac.numerator * 10**20 // frac.denominator:020d}",
        "elapsed_sec": round(elapsed, 3),
    }


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: verify_crt.py <witness.json[.gz]> [automorphisms.json] [threads]", file=sys.stderr)
        sys.exit(2)
    w_path = Path(sys.argv[1])
    a_path = Path(sys.argv[2]) if len(sys.argv) >= 3 and sys.argv[2] != "--no-symmetry" else None
    threads = int(sys.argv[3]) if len(sys.argv) >= 4 else None
    res = verify_and_compute(w_path, a_path, threads=threads)
    dec = res["decimal_20"]
    print(f"Checker      : {res['checker']}")
    print(f"SHA-256      : {res['sha256']}")
    print(f"N={res['N']}, D={res['D']}, vertex_orbits={res['n_vertex_orbits']} (symmetry={res['symmetry_used']})")
    print(f"Check prime  : {res['check_prime']} PASSED (red_chk={res['red_check_residue']}, blue_chk={res['blue_check_residue']})")
    print(f"Red raw      : {res['red_num']}")
    print(f"Blue raw     : {res['blue_num']}")
    print(f"Total raw    : {res['total_num']} / {res['raw_denom']}")
    print(f"Reduced frac : {res['reduced_num']} / {res['reduced_den']}")
    print(f"Exact decimal: 0.{dec} (floor at 10^-20)")
    print(f"Elapsed      : {res['elapsed_sec']}s")


if __name__ == "__main__":
    main()
