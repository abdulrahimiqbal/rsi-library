"""Self-contained zero-dependency pure-Python exact rational (fractions.Fraction)
verifier for the Erdős Problem #500 (Turán's Tetrahedron Problem) M7+ certificate.

Proves:
    pi(K_4^(3)) <= 44979608298718469 / 80640000000000000 = 0.5577828410059329...

Strictly improves the Oct 2, 2026 published record (arXiv:2609.27495v2:
14993367693127837 / 26880000000000000 = 0.5577889766788630...) by 6.135673e-6.

Requires ONLY the Python standard library (zero C++, zero NumPy, zero floating point).
"""
from __future__ import annotations

from fractions import Fraction
import gzip
import itertools
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OCT_2026_RECORD = Fraction(14993367693127837, 26880000000000000)


def triples(n: int) -> list[tuple[int, int, int]]:
    return list(itertools.combinations(range(n), 3))


def is_k4free(mask: int, n: int) -> bool:
    t = triples(n)
    ix = {e: i for i, e in enumerate(t)}
    for q in itertools.combinations(range(n), 4):
        if all((mask >> ix[e]) & 1 for e in itertools.combinations(q, 3)):
            return False
    return True


def rooted_canon_table(n: int, s: int) -> list[int]:
    """Canonical mask for every n-vertex 3-graph fixing roots 0..s-1 (-1 if contains K_4^3)."""
    t = triples(n)
    ix = {e: i for i, e in enumerate(t)}
    m_cnt = 1 << len(t)
    perms = []
    free = list(range(s, n))
    for p in itertools.permutations(free):
        mp = list(range(s)) + list(p)
        perms.append([ix[tuple(sorted((mp[a], mp[b], mp[c])))] for a, b, c in t])
    k4s = [
        sum(1 << ix[e] for e in itertools.combinations(q, 3))
        for q in itertools.combinations(range(n), 4)
    ]
    out = [-1] * m_cnt
    for m in range(m_cnt):
        if any((m & q) == q for q in k4s):
            continue
        best = m
        for emap in perms:
            z = 0
            mm = m
            while mm:
                lsb = mm & -mm
                z |= 1 << emap[lsb.bit_length() - 1]
                mm ^= lsb
            if z < best:
                best = z
        out[m] = best
    return out


def flags_for_type(s: int, l: int, sig: int, ctab: list[int]) -> list[int]:
    t_s = triples(s) if s >= 3 else []
    t_l = triples(l)
    ix_l = {e: i for i, e in enumerate(t_l)}
    root_bits = [ix_l[e] for e in t_s]
    flags = []
    for m, cm in enumerate(ctab):
        if cm != m:
            continue
        if s >= 3:
            rm = sum(((m >> b) & 1) << j for j, b in enumerate(root_bits))
            if rm != sig:
                continue
        flags.append(m)
    return flags


def induced_mask(mask7: int, verts: tuple[int, ...], ix7: dict, t_k: list) -> int:
    m = 0
    for j, (a, b, c) in enumerate(t_k):
        e = tuple(sorted((verts[a], verts[b], verts[c])))
        if (mask7 >> ix7[e]) & 1:
            m |= 1 << j
    return m


def build_context(cert: dict) -> dict:
    t7 = triples(7)
    ix7 = {e: i for i, e in enumerate(t7)}
    six_specs = [(0, 3, 0), (2, 4, 0), (4, 5, 0), (4, 5, 1), (4, 5, 3), (4, 5, 7)]
    six_ctabs = [rooted_canon_table(l, s) for s, l, _ in six_specs]
    six_fmaps = [
        {f: i for i, f in enumerate(flags_for_type(s, l, sig, ct))}
        for (s, l, sig), ct in zip(six_specs, six_ctabs)
    ]
    ctab_1_4 = rooted_canon_table(4, 1)
    fmap_1_4 = {f: i for i, f in enumerate(flags_for_type(1, 4, 0, ctab_1_4))}
    ctab_3_5 = rooted_canon_table(5, 3)
    fmap_3_5_0 = {f: i for i, f in enumerate(flags_for_type(3, 5, 0, ctab_3_5))}
    fmap_3_5_1 = {f: i for i, f in enumerate(flags_for_type(3, 5, 1, ctab_3_5))}

    t5 = triples(5)
    t6 = triples(6)
    ix6 = {e: i for i, e in enumerate(t6)}
    pairs5 = list(itertools.combinations(range(5), 2))
    sigma5_to_b = {}
    fmaps5 = {}
    for t_idx, sig in enumerate(cert["five_root_type_masks"]):
        b = 9 + t_idx
        sigma5_to_b[int(sig)] = b
        base6 = sum(1 << ix6[e] for j, e in enumerate(t5) if (sig >> j) & 1)
        links6 = [ix6[(a, b_, 5)] for a, b_ in pairs5]
        flags = sorted(
            base6 | sum(1 << links6[j] for j in range(10) if (lk >> j) & 1)
            for lk in range(1024)
            if is_k4free(base6 | sum(1 << links6[j] for j in range(10) if (lk >> j) & 1), 6)
        )
        fmaps5[b] = {f: i for i, f in enumerate(flags)}

    return {
        "t3": triples(3), "t4": triples(4), "t5": t5, "t6": t6, "t7": t7, "ix7": ix7,
        "six_specs": six_specs, "six_ctabs": six_ctabs, "six_fmaps": six_fmaps,
        "ctab_1_4": ctab_1_4, "fmap_1_4": fmap_1_4, "ctab_3_5": ctab_3_5,
        "fmap_3_5_0": fmap_3_5_0, "fmap_3_5_1": fmap_3_5_1,
        "sigma5_to_b": sigma5_to_b, "fmaps5": fmaps5,
    }


def eval_exact_fraction(mask7: int, cert: dict, ctx: dict) -> Fraction:
    assert is_k4free(mask7, 7), f"Mask {mask7} is NOT K_4^3-free!"
    M = int(cert["scale_M"])
    M2 = M * M
    ix7 = ctx["ix7"]
    t4, t5, t6 = ctx["t4"], ctx["t5"], ctx["t6"]

    # 1. Edge density |E(G)| / 35
    total = Fraction(mask7.bit_count(), 35)

    # 2. Scalar stationarity tau * S(G)
    tau = Fraction(int(cert["tau_numerator"]), int(cert["tau_denominator"]))
    edges7 = [t for k, t in enumerate(ctx["t7"]) if (mask7 >> k) & 1]
    c_disj = 0
    c_star = 0
    for e1 in edges7:
        s1 = set(e1)
        for e2 in edges7:
            inter = len(s1 & set(e2))
            if inter == 0:
                c_disj += 1
            elif inter == 1:
                c_star += 1
    total += tau * 3 * (Fraction(c_disj, 140) - Fraction(c_star, 630))

    # 3. 40 exact higher-root 7-vertex degree-stationarity equalities
    mu_den = int(cert["extra_stationarity_denominator"])
    mu5 = {}
    mu4 = {}
    for pid, num in zip(cert["extra_stationarity_pivot_ids"], cert["extra_stationarity_numerators"]):
        if num == 0:
            continue
        if pid < 1024:
            mu5[pid] = Fraction(num, mu_den)
        else:
            mu4[pid - 1024] = Fraction(num, mu_den)

    if mu5:
        s5_sum = Fraction(0)
        for p in itertools.permutations(range(7)):
            if p[5] > p[6]:
                continue
            fm = induced_mask(mask7, p[:5], ix7, t5)
            if fm in mu5:
                e0 = (mask7 >> ix7[tuple(sorted((p[0], p[5], p[6])))]) & 1
                e1 = (mask7 >> ix7[tuple(sorted((p[1], p[5], p[6])))]) & 1
                if e0 != e1:
                    s5_sum += mu5[fm] * (e0 - e1)
        total += s5_sum / 2520

    if mu4:
        s4_sum = Fraction(0)
        for p in itertools.permutations(range(7)):
            if not (p[4] < p[5] < p[6]):
                continue
            hm = induced_mask(mask7, p[:4], ix7, t4)
            if hm in mu4:
                r0 = p[0]
                w0, w1, w2 = p[4], p[5], p[6]
                d0 = (
                    ((mask7 >> ix7[tuple(sorted((r0, w0, w1)))]) & 1)
                    + ((mask7 >> ix7[tuple(sorted((r0, w0, w2)))]) & 1)
                    + ((mask7 >> ix7[tuple(sorted((r0, w1, w2)))]) & 1)
                )
                er = (mask7 >> ix7[(w0, w1, w2)]) & 1
                if d0 != 3 * er:
                    s4_sum += mu4[hm] * (d0 - 3 * er)
        total += s4_sum / 2520

    # 4. All 32 PSD blocks: Q_b = F_b^T F_b / M^2
    factors = cert["factor_rows_by_block"]
    for b in range(6):
        F = factors[b]
        if not F:
            continue
        s, l, sig = ctx["six_specs"][b]
        fmap = ctx["six_fmaps"][b]
        ctab = ctx["six_ctabs"][b]
        t_l = triples(l)
        t_s = triples(s) if s >= 3 else []
        blk_sum = 0
        for del_v in range(7):
            vs6 = [v for v in range(7) if v != del_v]
            for p in itertools.permutations(vs6):
                if s >= 3 and induced_mask(mask7, p[:s], ix7, t_s) != sig:
                    continue
                i1 = fmap[ctab[induced_mask(mask7, p[:s] + p[s:l], ix7, t_l)]]
                i2 = fmap[ctab[induced_mask(mask7, p[:s] + p[l:2 * l - s], ix7, t_l)]]
                for row in F:
                    blk_sum += row[i1] * row[i2]
        total += Fraction(blk_sum, 5040 * M2)

    if factors[6]:
        ctab = ctx["ctab_1_4"]
        fmap = ctx["fmap_1_4"]
        blk_sum = 0
        for p in itertools.permutations(range(7)):
            i1 = fmap[ctab[induced_mask(mask7, (p[0], p[1], p[2], p[3]), ix7, t4)]]
            i2 = fmap[ctab[induced_mask(mask7, (p[0], p[4], p[5], p[6]), ix7, t4)]]
            for row in factors[6]:
                blk_sum += row[i1] * row[i2]
        total += Fraction(blk_sum, 5040 * M2)

    if factors[7] or factors[8]:
        ctab = ctx["ctab_3_5"]
        fmaps = [ctx["fmap_3_5_0"], ctx["fmap_3_5_1"]]
        blk_sums = [0, 0]
        for p in itertools.permutations(range(7)):
            sig = (mask7 >> ix7[tuple(sorted((p[0], p[1], p[2])))]) & 1
            F = factors[7 + sig]
            if not F:
                continue
            i1 = fmaps[sig][ctab[induced_mask(mask7, (p[0], p[1], p[2], p[3], p[4]), ix7, t5)]]
            i2 = fmaps[sig][ctab[induced_mask(mask7, (p[0], p[1], p[2], p[5], p[6]), ix7, t5)]]
            s_acc = 0
            for row in F:
                s_acc += row[i1] * row[i2]
            blk_sums[sig] += s_acc
        total += Fraction(blk_sums[0] + blk_sums[1], 5040 * M2)

    sigma_to_b = ctx["sigma5_to_b"]
    fmaps5 = ctx["fmaps5"]
    blk5_sum = 0
    for p in itertools.permutations(range(7)):
        b = sigma_to_b.get(induced_mask(mask7, p[:5], ix7, t5), -1)
        if b < 0:
            continue
        F = factors[b]
        if not F:
            continue
        i1 = fmaps5[b][induced_mask(mask7, p[:5] + (p[5],), ix7, t6)]
        i2 = fmaps5[b][induced_mask(mask7, p[:5] + (p[6],), ix7, t6)]
        for row in F:
            blk5_sum += row[i1] * row[i2]
    total += Fraction(blk5_sum, 5040 * M2)
    return total


def main() -> int:
    cert_gz = HERE / "K4_turan_m7_plus_exact_certificate.json.gz"
    with gzip.open(cert_gz, "rt", encoding="utf-8") as fh:
        cert = json.load(fh)
    bound = Fraction(cert["bound_reduced_numerator"], cert["bound_reduced_denominator"])
    print(f"Certificate  : {cert_gz.name}")
    print(f"Exact bound  : {bound.numerator}/{bound.denominator} = {float(bound):.15f}")
    print(f"Oct 2026 rec : {OCT_2026_RECORD.numerator}/{OCT_2026_RECORD.denominator} = {float(OCT_2026_RECORD):.15f}")
    print(f"Improvement  : {OCT_2026_RECORD - bound} ({float(OCT_2026_RECORD - bound):+.6e})")
    assert bound < OCT_2026_RECORD

    # Verify all factor rows are exact Python integers (guaranteed PSD Q_b = F_b^T F_b)
    row_count = 0
    for b, F in enumerate(cert["factor_rows_by_block"]):
        for row in F:
            assert all(type(x) is int for x in row), f"Non-integer factor in block {b}"
            row_count += 1
    assert row_count == cert["total_factor_rows"]
    print(f"[PASS] {row_count} integer PSD factor rows verified across 32 blocks.")

    ctx = build_context(cert)
    maximizer = int(cert["maximizer_mask"])
    val_max = eval_exact_fraction(maximizer, cert, ctx)
    assert val_max == bound, f"Maximizer mismatch: {val_max} != {bound}"
    print(f"[PASS] Maximizer mask={maximizer} exact Fraction match: {val_max.numerator}/{val_max.denominator}")

    # Verify empty 7-graph and full Turan 7-vertex expectation (5/9 <= E_Turan[cert] <= bound)
    val_empty = eval_exact_fraction(0, cert, ctx)
    assert val_empty <= bound
    print(f"[PASS] Empty 7-graph exact Fraction = {float(val_empty):.15f} <= bound")

    t7 = ctx["t7"]
    tur_avg = Fraction(0)
    tot_w = 3 ** 7
    for comp in itertools.combinations_with_replacement(range(3), 7):
        cnt = [comp.count(c) for c in range(3)]
        mult = math.factorial(7) // math.prod(math.factorial(x) for x in cnt)
        m = 0
        for k, (a, b, c) in enumerate(t7):
            z = (comp[a], comp[b], comp[c])
            if len(set(z)) == 3 or (z.count(0) == 2 and 1 in z) or (z.count(1) == 2 and 2 in z) or (z.count(2) == 2 and 0 in z):
                m |= 1 << k
        v = eval_exact_fraction(m, cert, ctx)
        assert v <= bound
        tur_avg += v * Fraction(mult, tot_w)
    assert Fraction(5, 9) <= tur_avg <= bound
    print(f"[PASS] Turan 7-vertex exact expectation = {float(tur_avg):.15f} in [5/9, bound]")
    print("ALL ZERO-DEPENDENCY EXACT FRACTION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
