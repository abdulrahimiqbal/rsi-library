#!/usr/bin/env python3
"""Independent Zero-Float Exact Rational Verifier A (Pure 128/256-bit Integer Arithmetic).

Verifies a rational-step-graphon-v1 witness for Erdős (1962) K_4 Ramsey multiplicity (C_{89a}).
Uses ZERO floating-point arithmetic and ZERO modular CRT: accumulates exact monochromatic K_4
numerators directly in C99 128/256-bit unsigned integer arithmetic and reduces via Python's
arbitrary-precision Fraction.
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


def compile_kernel() -> ctypes.CDLL:
    src = HERE / "verify_int128.c"
    so = HERE / "libverify_int128.so"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.check_call(
            ["cc", "-O3", "-pthread", "-shared", "-fPIC", str(src), "-o", str(so)]
        )
    lib = ctypes.CDLL(str(so))
    lib.exact_k4_u256.argtypes = [
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.exact_k4_u256.restype = ctypes.c_int
    return lib


def verify_and_compute(
    witness_path: Path,
    automorphisms_path: Path | None = None,
    threads: int | None = None,
) -> dict:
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
    if len(weights) != N:
        raise ValueError("block_weights length mismatch")
    if any(int(w) != 1 for w in weights):
        raise ValueError("verify_int128 requires equal unit block_weights=1")
    if not (1 <= D <= (1 << 20)):
        raise ValueError(f"D={D} exceeds exact uint128 kernel precondition D <= 2^20")
    if not (1 <= N <= 4096):
        raise ValueError(f"N={N} exceeds kernel precondition N <= 4096")

    # Validate matrix symmetry & bounds in exact integer arithmetic
    R_flat = array.array("I", [0]) * (N * N)
    B_flat = array.array("I", [0]) * (N * N)
    for i in range(N):
        row = rows[i]
        if len(row) != N:
            raise ValueError(f"Row {i} length != {N}")
        base = i * N
        for j, val in enumerate(row):
            if not isinstance(val, int) or isinstance(val, bool) or val < 0 or val > D:
                raise ValueError(f"Out-of-range entry R[{i},{j}]={val!r} for D={D}")
            R_flat[base + j] = val
            B_flat[base + j] = D - val
    for i in range(N):
        base_i = i * N
        for j in range(i + 1, N):
            if R_flat[base_i + j] != R_flat[j * N + i]:
                raise ValueError(f"Asymmetric matrix at ({i},{j}): {R_flat[base_i + j]} != {R_flat[j * N + i]}")

    # Optional automorphism symmetry verification (entrywise!)
    if automorphisms_path is not None:
        gens = json.loads(automorphisms_path.read_text())
        for gi, g in enumerate(gens):
            if len(g) != N or sorted(g) != list(range(N)):
                raise ValueError(f"Generator {gi} is not a bijection on 0..{N-1}")
            for i in range(N):
                gi_base = g[i] * N
                i_base = i * N
                for j in range(N):
                    if R_flat[gi_base + g[j]] != R_flat[i_base + j]:
                        raise ValueError(f"Generator {gi} fails symmetry at ({i},{j})")
        # BFS vertex orbits
        seen = [-1] * N
        reps_list = []
        mults_list = []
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

    lib = compile_kernel()
    n_threads = threads or os.cpu_count() or 4
    reps_arr = array.array("i", reps_list)
    mults_arr = array.array("Q", mults_list)

    def run_color(buf: array.array) -> int:
        out = (ctypes.c_uint64 * 4)()
        rc = lib.exact_k4_u256(
            N,
            D,
            buf.buffer_info()[0],
            len(reps_list),
            reps_arr.buffer_info()[0],
            mults_arr.buffer_info()[0],
            n_threads,
            out,
        )
        if rc != 0:
            raise RuntimeError(f"exact_k4_u256 failed with code {rc}")
        return int(out[0]) | (int(out[1]) << 64) | (int(out[2]) << 128) | (int(out[3]) << 192)

    red_num = run_color(R_flat)
    blue_num = run_color(B_flat)
    total_num = red_num + blue_num
    denom = (N ** 4) * (D ** 6)
    frac = Fraction(total_num, denom)
    elapsed = time.perf_counter() - t0
    return {
        "checker": "verify_int128 (zero-float pure 128/256-bit integer)",
        "file": str(witness_path),
        "sha256": sha256,
        "N": N,
        "D": D,
        "n_vertex_orbits": len(reps_list),
        "symmetry_used": automorphisms_path is not None,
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
        print("Usage: verify_int128.py <witness.json[.gz]> [automorphisms.json] [threads]", file=sys.stderr)
        sys.exit(2)
    w_path = Path(sys.argv[1])
    a_path = Path(sys.argv[2]) if len(sys.argv) >= 3 and sys.argv[2] != "--no-symmetry" else None
    threads = int(sys.argv[3]) if len(sys.argv) >= 4 else None
    res = verify_and_compute(w_path, a_path, threads=threads)
    dec = res["decimal_20"]
    print(f"Checker      : {res['checker']}")
    print(f"SHA-256      : {res['sha256']}")
    print(f"N={res['N']}, D={res['D']}, vertex_orbits={res['n_vertex_orbits']} (symmetry={res['symmetry_used']})")
    print(f"Red raw      : {res['red_num']}")
    print(f"Blue raw     : {res['blue_num']}")
    print(f"Total raw    : {res['total_num']} / {res['raw_denom']}")
    print(f"Reduced frac : {res['reduced_num']} / {res['reduced_den']}")
    print(f"Exact decimal: 0.{dec} (floor at 10^-20)")
    print(f"Elapsed      : {res['elapsed_sec']}s")


if __name__ == "__main__":
    main()
