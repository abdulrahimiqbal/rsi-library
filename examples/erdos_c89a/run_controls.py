#!/usr/bin/env python3
"""Independent brute-force & planted negative controls for verify_int128 and verify_crt."""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import random
import tempfile

import verify_crt
import verify_int128


def brute_force_k4(R: list[list[int]], D: int) -> tuple[int, int, Fraction]:
    N = len(R)
    red = 0
    blue = 0
    for i in range(N):
        Ri = R[i]
        for j in range(N):
            Rij = Ri[j]
            Bij = D - Rij
            Rj = R[j]
            for k in range(N):
                Rik = Ri[k]
                Rjk = Rj[k]
                Bik = D - Rik
                Bjk = D - Rjk
                Rk = R[k]
                for l in range(N):
                    Ril = Ri[l]
                    Rjl = Rj[l]
                    Rkl = Rk[l]
                    red += Rij * Rik * Ril * Rjk * Rjl * Rkl
                    blue += Bij * Bik * (D - Ril) * Bjk * (D - Rjl) * (D - Rkl)
    return red, blue, Fraction(red + blue, (N ** 4) * (D ** 6))


def main() -> None:
    rng = random.Random(20261205)
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)

        # 1. Brute-force agreement on 16 random symmetric matrices (including nonzero diagonals & max D=2^20!)
        for idx, (N, D) in enumerate(
            [(4, 1), (5, 7), (6, 36), (7, 1000), (8, 65536), (9, 1 << 20), (10, 1 << 20)]
            + [(rng.randint(5, 9), rng.choice([1, 13, 256, 100000, 1 << 20])) for _ in range(9)]
        ):
            R = [[0] * N for _ in range(N)]
            for i in range(N):
                for j in range(i, N):
                    # Include boundary 0, boundary D, and interior values (including nonzero diagonal!)
                    roll = rng.random()
                    val = 0 if roll < 0.25 else (D if roll < 0.5 else rng.randint(0, D))
                    R[i][j] = val
                    R[j][i] = val
            wf = tdir / f"rand_{idx}.json"
            wf.write_text(json.dumps({
                "schema": "rational-step-graphon-v1",
                "block_weights": [1] * N,
                "edge_probability_denominator": D,
                "red_probability_numerators": R,
            }))
            bf_r, bf_b, bf_f = brute_force_k4(R, D)
            a = verify_int128.verify_and_compute(wf, None, threads=2)
            b = verify_crt.verify_and_compute(wf, None, threads=2)
            assert (a["red_num"], a["blue_num"]) == (bf_r, bf_b), f"int128 mismatch on case {idx}"
            assert (b["red_num"], b["blue_num"]) == (bf_r, bf_b), f"crt mismatch on case {idx}"
            assert Fraction(a["reduced_num"], a["reduced_den"]) == bf_f
            assert Fraction(b["reduced_num"], b["reduced_den"]) == bf_f
        print("PASS: 16/16 random small matrices (N=4..10, D up to 2^20, nonzero diagonals) match O(N^4) brute force BIT-FOR-BIT!")

        # 2. Symmetric Cayley matrix with cyclic shift generator + false generator negative control
        N, D = 8, 1 << 20
        profile = [rng.randint(0, D) for _ in range(N)]
        for z in range(1, N):
            profile[N - z] = profile[z]
        R_sym = [[profile[(j - i) % N] for j in range(N)] for i in range(N)]
        wf_sym = tdir / "sym.json"
        wf_sym.write_text(json.dumps({
            "schema": "rational-step-graphon-v1",
            "block_weights": [1] * N,
            "edge_probability_denominator": D,
            "red_probability_numerators": R_sym,
        }))
        gen_ok = tdir / "gen_ok.json"
        gen_ok.write_text(json.dumps([[(i + 1) % N for i in range(N)]]))
        bf_r, bf_b, _ = brute_force_k4(R_sym, D)
        a_sym = verify_int128.verify_and_compute(wf_sym, gen_ok, threads=2)
        b_sym = verify_crt.verify_and_compute(wf_sym, gen_ok, threads=2)
        assert (a_sym["red_num"], a_sym["blue_num"]) == (bf_r, bf_b)
        assert (b_sym["red_num"], b_sym["blue_num"]) == (bf_r, bf_b)
        assert a_sym["n_vertex_orbits"] == 1 and b_sym["n_vertex_orbits"] == 1
        print("PASS: Exact automorphism orbit reduction matches O(N^4) brute force BIT-FOR-BIT!")

        # 3. Planted 1-ULP sensitivity control (perturb one symmetric pair by +1 -> must change exact numerator!)
        R_pert = [row[:] for row in R_sym]
        R_pert[0][1] = (R_pert[0][1] + 1) if R_pert[0][1] < D else (R_pert[0][1] - 1)
        R_pert[1][0] = R_pert[0][1]
        wf_pert = tdir / "pert.json"
        wf_pert.write_text(json.dumps({
            "schema": "rational-step-graphon-v1",
            "block_weights": [1] * N,
            "edge_probability_denominator": D,
            "red_probability_numerators": R_pert,
        }))
        a_p = verify_int128.verify_and_compute(wf_pert, None, threads=2)
        b_p = verify_crt.verify_and_compute(wf_pert, None, threads=2)
        assert a_p["red_num"] == b_p["red_num"] and a_p["red_num"] != bf_r
        # And the original generator MUST be rejected on the perturbed matrix!
        for mod in (verify_int128, verify_crt):
            try:
                mod.verify_and_compute(wf_pert, gen_ok, threads=2)
                raise AssertionError(f"{mod.__name__} failed to reject broken symmetry!")
            except ValueError:
                pass
        print("PASS: 1-ULP perturbation changes exact numerator and broken symmetry is rejected by BOTH checkers!")

        # 4. Planted negative controls: asymmetric entry & out-of-range entry rejected!
        R_asym = [row[:] for row in R_sym]
        R_asym[0][2] = (R_asym[0][2] + 1) % (D + 1)
        wf_asym = tdir / "asym.json"
        wf_asym.write_text(json.dumps({
            "schema": "rational-step-graphon-v1",
            "block_weights": [1] * N,
            "edge_probability_denominator": D,
            "red_probability_numerators": R_asym,
        }))
        R_oob = [row[:] for row in R_sym]
        R_oob[0][0] = D + 1
        wf_oob = tdir / "oob.json"
        wf_oob.write_text(json.dumps({
            "schema": "rational-step-graphon-v1",
            "block_weights": [1] * N,
            "edge_probability_denominator": D,
            "red_probability_numerators": R_oob,
        }))
        for bad_f in (wf_asym, wf_oob):
            for mod in (verify_int128, verify_crt):
                try:
                    mod.verify_and_compute(bad_f, None, threads=2)
                    raise AssertionError(f"{mod.__name__} failed to reject {bad_f.name}")
                except ValueError:
                    pass
        print("PASS: Asymmetric and out-of-range matrices rejected by BOTH checkers!")


if __name__ == "__main__":
    main()
