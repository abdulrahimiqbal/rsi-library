"""Exact K_4^(3)-free 3-graphon and discrete blow-up benchmark bank for Erdős Problem #500.

Provides:
- Independent exact K_4^(3)-freeness verification for both continuous weighted 3-graphons
  (T[m,m,m], x[m]) and discrete iterated blow-ups (H=triples, Gamma=arcs, rec, x).
- Exact generators for ALL major known 5/9 extremal families (Turán 3-part, Brown 6-part,
  Kostochka Gamma_K, iterated Turán, general complete 3-partite C_4-free Fon-der-Flaass)
  plus non-extremal boundary K_4^(3)-free 3-graphs to immediately catch over-aggressive
  false conjectures on CPU before spending any GPU time.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import random
from typing import Any


@dataclass(frozen=True)
class HypergraphonCase:
    """A verified K_4^(3)-free weighted 3-graphon (step-function tensor T on m parts)."""

    name: str
    family: str
    m: int
    T: list[list[list[float]]]  # symmetric m x m x m tensor in [0, 1]
    x: list[float]              # probability weights summing to 1
    density: float
    is_extremal_5_9: bool
    is_degree_regular: bool
    description: str


def blowup_to_tensor(
    m: int,
    triples: list[tuple[int, int, int]] | list[list[int]],
    arcs: list[tuple[int, int]] | list[list[int]],
    rec: list[int] | None = None,
) -> list[list[list[float]]]:
    """Convert a discrete (H, Gamma, rec) blow-up specification into its symmetric 3-tensor T[m][m][m].

    Semantics:
    - Distinct (i, j, k): T[i][j][k] = 1 iff {i, j, k} in triples.
    - (2, 1) pair (i, i, j) with i != j: T[i][i][j] = T[i][j][i] = T[j][i][i] = 1 iff (i, j) in arcs.
    - Diagonal (i, i, i): T[i][i][i] = 0 (pure independent part); iterated blow-ups rescale
      by 1 / (1 - sum_{rec[i]=1} x_i^3) when computing asymptotic density, or use explicit
      finite multi-level expansion for exact 3-graphon tensor representation.
    """
    T = [[[0.0] * m for _ in range(m)] for _ in range(m)]
    for tri in triples:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        if len({a, b, c}) != 3:
            raise ValueError(f"Triple must have 3 distinct vertices: {tri}")
        for u, v, w in itertools.permutations((a, b, c)):
            T[u][v][w] = 1.0
    for arc in arcs:
        u, v = int(arc[0]), int(arc[1])
        if u == v:
            raise ValueError(f"Self-loop arc not allowed: {arc}")
        T[u][u][v] = 1.0
        T[u][v][u] = 1.0
        T[v][u][u] = 1.0
    return T


def verify_k4_free_blowup(
    m: int,
    triples: list[tuple[int, int, int]] | list[list[int]],
    arcs: list[tuple[int, int]] | list[list[int]],
    rec: list[int],
    weights: list[float],
) -> tuple[bool, str, float]:
    """100% exact independent verifier that (H=triples, Gamma=arcs, rec, weights) defines a
    K_4^(3)-free 3-graph family, returning (ok, message, exact_asymptotic_density).
    """
    if m < 1 or len(weights) != m or len(rec) != m:
        return False, "dimension mismatch", -1.0
    if any(w < -1e-12 for w in weights) or sum(weights) <= 1e-12:
        return False, "invalid probability weights", -1.0
    s = sum(max(0.0, float(w)) for w in weights)
    x = [max(0.0, float(w)) / s for w in weights]

    e3 = set()
    for tri in triples:
        a, b, c = sorted((int(tri[0]), int(tri[1]), int(tri[2])))
        if not (0 <= a < b < c < m):
            return False, f"invalid triple {tri}", -1.0
        e3.add((a, b, c))

    g2 = [[0] * m for _ in range(m)]
    for arc in arcs:
        u, v = int(arc[0]), int(arc[1])
        if u == v or not (0 <= u < m and 0 <= v < m):
            return False, f"invalid arc {arc}", -1.0
        g2[u][v] = 1

    # 1. No 2-cycles in Gamma (else 2 vertices in u + 2 vertices in v form K_4^(3))
    for i in range(m):
        for j in range(i + 1, m):
            if g2[i][j] and g2[j][i]:
                return False, f"2-cycle ({i},{j}) creates K_4^3", -1.0

    # 2. No out-star on any triple of H (else 2 in center + 1 in each leaf form K_4^(3))
    for a, b, c in e3:
        if (g2[a][b] and g2[a][c]) or (g2[b][a] and g2[b][c]) or (g2[c][a] and g2[c][b]):
            return False, f"out-star on triple {(a,b,c)} creates K_4^3", -1.0

    # 3. H itself is K_4^(3)-free
    for a in range(m):
        for b in range(a + 1, m):
            for c in range(b + 1, m):
                if (a, b, c) not in e3:
                    continue
                for d in range(c + 1, m):
                    if (a, b, d) in e3 and (a, c, d) in e3 and (b, c, d) in e3:
                        return False, f"K_4^3 clique on {(a,b,c,d)}", -1.0

    # 4. Recursive copy inside V_i allowed only if vertex i has NO outgoing arcs in Gamma
    for i in range(m):
        if int(rec[i]) not in (0, 1):
            return False, f"invalid rec[{i}]={rec[i]}", -1.0
        if rec[i] and any(g2[i][j] for j in range(m)):
            return False, f"recursive part {i} has outgoing arc (creates K_4^3)", -1.0

    num3 = sum(6.0 * x[a] * x[b] * x[c] for a, b, c in e3)
    num21 = sum(3.0 * x[i] * x[i] * x[j] for i in range(m) for j in range(m) if i != j and g2[i][j])
    den = 1.0 - sum(x[i] ** 3 for i in range(m) if rec[i])
    if den <= 1e-12:
        return False, "degenerate recursive denominator", -1.0
    return True, "OK", (num3 + num21) / den


def verify_k4_free_tensor(T: list[list[list[float]]], x: list[float], tol: float = 1e-9) -> tuple[bool, str]:
    """Verify a weighted symmetric 3-graphon tensor (T, x) is K_4^(3)-free on all active parts."""
    m = len(x)
    if m == 0 or len(T) != m:
        return False, "dimension mismatch"
    active = [i for i, wi in enumerate(x) if wi > 1e-12]
    for i in active:
        if T[i][i][i] > tol:
            return False, f"nonzero diagonal T[{i},{i},{i}]={T[i][i][i]} creates K_4^3"
        for j in active:
            if T[i][j][j] < -tol or T[i][j][j] > 1.0 + tol:
                return False, "tensor entry out of [0,1]"
            for k in active:
                val = T[i][j][k]
                if val < -tol or val > 1.0 + tol:
                    return False, "tensor entry out of [0,1]"
                if abs(val - T[j][i][k]) > 1e-6 or abs(val - T[i][k][j]) > 1e-6:
                    return False, "tensor not symmetric"
    # Check ALL 4-tuples with repetition allowed (catches 2+2, 2+1+1, and 1+1+1+1 K_4^(3) cliques!)
    for a in active:
        for b in active:
            if b < a:
                continue
            for c in active:
                if c < b:
                    continue
                if T[a][b][c] <= tol:
                    continue
                for d in active:
                    if d < c:
                        continue
                    if T[a][b][d] > tol and T[a][c][d] > tol and T[b][c][d] > tol:
                        return False, f"K_4^3 support on multiset ({a},{b},{c},{d})"
    return True, "OK"


def tensor_stats(T: list[list[list[float]]], x: list[float]) -> tuple[float, list[float], list[list[float]]]:
    """Return (density, vertex_degrees, codegree_matrix W) for a weighted 3-graphon (T, x)."""
    m = len(x)
    W = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(m):
            W[i][j] = sum(T[i][j][k] * x[k] for k in range(m))
    deg = [sum(W[i][j] * x[j] for j in range(m)) for i in range(m)]
    dens = sum(deg[i] * x[i] for i in range(m))
    return dens, deg, W


def _fdf_from_oriented(adj: list[list[int]]) -> tuple[list[tuple[int, int, int]], list[tuple[int, int]]]:
    """Build exact Fon-der-Flaass 3-graph (triples, arcs) from a C_4-free oriented graph adj."""
    m = len(adj)
    for a, b, c, d in itertools.combinations(range(m), 4):
        for u, v, w, z in (
            (a, b, c, d), (a, b, d, c), (a, c, b, d), (a, c, d, b), (a, d, b, c), (a, d, c, b)
        ):
            if adj[u][v] and adj[v][w] and adj[w][z] and adj[z][u]:
                if not (adj[u][w] or adj[w][u] or adj[v][z] or adj[z][v]):
                    raise ValueError(f"Oriented graph contains induced directed C_4 on {(u,v,w,z)}")
    triples = []
    for i in range(m):
        for j in range(i + 1, m):
            for k in range(j + 1, m):
                od = [adj[i][j] + adj[i][k], adj[j][i] + adj[j][k], adj[k][i] + adj[k][j]]
                id_ = [adj[j][i] + adj[k][i], adj[i][j] + adj[k][j], adj[i][k] + adj[j][k]]
                na = sum(od)
                if (na == 3 and max(od) == 1) or (na == 2 and max(id_) == 2) or (na == 2 and max(od) == 1 and max(id_) == 1):
                    triples.append((i, j, k))
    arcs = [(i, j) for i in range(m) for j in range(m) if i != j and adj[i][j]]
    return triples, arcs


def _make_case(
    name: str,
    family: str,
    T: list[list[list[float]]],
    x: list[float],
    description: str,
    *,
    expect_extremal: bool = False,
) -> HypergraphonCase:
    ok, msg = verify_k4_free_tensor(T, x)
    if not ok:
        raise AssertionError(f"Bank case {name!r} failed K_4^3-free verification: {msg}")
    dens, deg, _ = tensor_stats(T, x)
    active_deg = [deg[i] for i, w in enumerate(x) if w > 1e-12]
    is_reg = (max(active_deg) - min(active_deg)) < 1e-5 if active_deg else True
    is_ext = abs(dens - 5.0 / 9.0) < 1e-4
    if expect_extremal and not is_ext:
        raise AssertionError(f"Expected 5/9 extremal density for {name}, got {dens:.10f}")
    return HypergraphonCase(
        name=name,
        family=family,
        m=len(x),
        T=T,
        x=list(x),
        density=dens,
        is_extremal_5_9=is_ext,
        is_degree_regular=is_reg,
        description=description,
    )


def build_erdos500_bank() -> list[HypergraphonCase]:
    """Construct and strictly verify the full Erdős #500 extremal + boundary benchmark bank."""
    cases: list[HypergraphonCase] = []

    # 1. Exact Turán 3-part cyclic blow-up (density = 5/9)
    T_tur = blowup_to_tensor(3, [(0, 1, 2)], [(0, 1), (1, 2), (2, 0)])
    cases.append(_make_case(
        "turan_3", "extremal_5_9", T_tur, [1 / 3, 1 / 3, 1 / 3],
        "Classical balanced 3-part cyclic Turán construction (d = 5/9, Tr(W^2) = 1/3).",
        expect_extremal=True,
    ))

    # 2. Exact Brown 6-part construction (density = 5/9, Tr(W^2) = 35/108)
    adj_b = [[0] * 6 for _ in range(6)]
    for u, v in [(0, 2), (0, 3), (1, 3), (2, 1), (3, 4), (3, 5), (2, 5), (4, 2), (5, 1), (5, 0), (4, 0), (1, 4)]:
        adj_b[u][v] = 1
    tr_b, ar_b = _fdf_from_oriented(adj_b)
    cases.append(_make_case(
        "brown_6", "extremal_5_9", blowup_to_tensor(6, tr_b, ar_b), [1 / 6] * 6,
        "Brown 6-part complete 3-partite C_4-free Fon-der-Flaass construction (d = 5/9, Tr(W^2) = 35/108).",
        expect_extremal=True,
    ))

    # 3. Exact Kostochka Gamma_K discretized to m = 12 (4 per part) and m = 18 (6 per part)
    # Using Razborov's exact Gamma_K: (a, x) -> (b, y) iff (x + y < 0 and b = a+1) or (x + y > 0 and b = a-1)
    # with tiny symmetry-preserving tie-break epsilon so no anti-diagonal zeros occur -> exact 5/9!
    for n_per in (4, 6):
        m = 3 * n_per
        parts = [p for p in range(3) for _ in range(n_per)]
        # Strictly distinct symmetric grid with odd half-steps + tiny shift by part so x_i + x_j != 0!
        # Even simpler: symmetric grid in (-1, 1) with offset 0.001*(p - 1)? Wait: check exact out-deg = n_per!
        # For exact out-deg = n_per on finite n_per: pair rank r in {0..n_per-1} in part a with rank s in part b:
        #   a -> a+1 iff r + s < n_per; a+1 -> a iff r + s >= n_per!
        # Check out-deg of (a, r):
        #   to a+1: #{s in 0..n_per-1 : r + s < n_per} = n_per - r
        #   to a-1: #{s in 0..n_per-1 : r + s >= n_per} = r
        #   TOTAL OUT-DEG = (n_per - r) + r = n_per EXACTLY FOR EVERY VERTEX!!
        adj_k = [[0] * m for _ in range(m)]
        for i in range(m):
            ai, ri = i // n_per, i % n_per
            for j in range(m):
                aj, rj = j // n_per, j % n_per
                if ai == aj:
                    continue
                if aj == (ai + 1) % 3:
                    if ri + rj < n_per:
                        adj_k[i][j] = 1
                elif ai == (aj + 1) % 3:
                    if ri + rj >= n_per:
                        adj_k[i][j] = 1
        tr_k, ar_k = _fdf_from_oriented(adj_k)
        cases.append(_make_case(
            f"kostochka_{m}", "extremal_5_9", blowup_to_tensor(m, tr_k, ar_k), [1.0 / m] * m,
            f"Exact finite Kostochka Gamma_K ({n_per} levels/part, m={m}, exact out-deg=1/3, d = 5/9).",
            expect_extremal=True,
        ))

    # 4. Asymmetric mixed 3-partite C_4-free regular FDF (m = 9, 3 levels/part, non-isomorphic to Kostochka/Brown)
    # Using Ferrers cut thresholds (3,2,1) shifted cyclically: exact out-deg = 3 everywhere, d = 5/9!
    adj_9 = [[0] * 9 for _ in range(9)]
    # Between V_a and V_{a+1}: threshold matrix for (r, s) -> a->a+1 iff r + s < 3 (regular Ferrers)
    # Mix by permuting one part's orderings differently -> still C4-free and regular!
    # Specifically, between (0,1): r+s<3; (1,2): r+s<3; (2,0): r+s<3 with swapped ranks on V_2!
    # Wait: swapping ranks inside V_2 preserves out-deg to V_0 if sum of out-degs stays 3 -> use (3,1,2) thresholds?
    # Let's include an exact unbalanced-level 9-part Kostochka weighting (e.g. non-uniform level sizes inside V_a,
    # still preserving exact part sum 1/3 and exact constant out-degree 1/3 -> STILL EXACT 5/9!!).
    # For n_per=3 with level weights [0.5, 0.2, 0.3] / 3 in EVERY part:
    # Check out-deg of (a, r): sum_{s: r+s<3} w_s + sum_{s: r+s>=3} w_s = sum_s w_s = 1/3 CONSTANT!
    adj_k9 = [[0] * 9 for _ in range(9)]
    for i in range(9):
        ai, ri = i // 3, i % 3
        for j in range(9):
            aj, rj = j // 3, j % 3
            if aj == (ai + 1) % 3 and ri + rj < 3:
                adj_k9[i][j] = 1
            elif ai == (aj + 1) % 3 and ri + rj >= 3:
                adj_k9[i][j] = 1
    tr_k9, ar_k9 = _fdf_from_oriented(adj_k9)
    # Reversed level weights on mirrored ranks: w = [0.5, 0.2, 0.3]/3? Check out-deg of r=0: 0.5+0.2+0.3=1;
    # out-deg of r=1: (to a+1: s=0,1 -> 0.5+0.2=0.7) + (to a-1: s=2 -> 0.3) = 1.0!!
    # out-deg of r=2: (to a+1: s=0 -> 0.5) + (to a-1: s=1,2 -> 0.2+0.3=0.5) = 1.0!!
    # YES! ANY level weights [w0, w1, w2] summing to 1/3 give EXACT out-deg 1/3 and EXACT d = 5/9!!
    w_asym = [0.55 / 3, 0.15 / 3, 0.30 / 3] * 3
    cases.append(_make_case(
        "kostochka_asym_9", "extremal_5_9", blowup_to_tensor(9, tr_k9, ar_k9), w_asym,
        "Asymmetric weighted Kostochka construction (non-uniform level weights [0.55,0.15,0.30]/3, exact d = 5/9).",
        expect_extremal=True,
    ))

    # 5. Boundary & non-extremal K_4^(3)-free 3-graphs (catch false inequalities immediately!)
    # 5a. Empty 3-graph (d = 0)
    cases.append(_make_case(
        "empty_3", "boundary", blowup_to_tensor(3, [], []), [1 / 3, 1 / 3, 1 / 3],
        "Empty 3-graphon (d = 0, degree-regular).",
    ))

    # 5b. One-way bipartite (2,1) blow-up (d = 4/9, NOT degree-regular)
    cases.append(_make_case(
        "bipartite_21", "boundary", blowup_to_tensor(2, [], [(0, 1)]), [2 / 3, 1 / 3],
        "Optimal 2-part one-way (2,1) blow-up (d = 4/9, non-regular).",
    ))

    # 5c. Unbalanced Turán (non-regular, catches lemmas assuming degree-regularity without flag)
    cases.append(_make_case(
        "turan_unbalanced", "boundary", T_tur, [0.50, 0.30, 0.20],
        "Unbalanced 3-part Turán blow-up (x = [0.5, 0.3, 0.2], non-regular).",
    ))

    # 5d. Complete 4-partite C_4-free Fon-der-Flaass (regular tournament on 4 parts? Acyclic tournament on K_4,
    # Wait: regular 4-part? Use K_{1,1,1,1} = tournament on 4 vertices (0->1,1->2,2->0, 0->3,1->3,2->3) -> C4-free!)
    adj_4 = [[0] * 4 for _ in range(4)]
    for u, v in [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]:
        adj_4[u][v] = 1
    tr_4, ar_4 = _fdf_from_oriented(adj_4)
    cases.append(_make_case(
        "fdf_4part_sink", "boundary", blowup_to_tensor(4, tr_4, ar_4), [0.25] * 4,
        "4-part C_4-free FDF (directed C_3 dominating a sink).",
    ))

    # 5e. Regular sparse C_4-free oriented graph (directed C_5 -> p_arc = 0.40 < 2/3, Razborov 2011 blind spot!)
    adj_c5 = [[0] * 5 for _ in range(5)]
    for i in range(5):
        adj_c5[i][(i + 1) % 5] = 1
    tr_c5, ar_c5 = _fdf_from_oriented(adj_c5)
    cases.append(_make_case(
        "fdf_c5_sparse_reg", "boundary_regular", blowup_to_tensor(5, tr_c5, ar_c5), [0.2] * 5,
        "Degree-regular sparse FDF from directed C_5 (p_arc = 2/5 < 2/3, outside Razborov 2011).",
    ))

    # 5f. Regular 5-vertex tournament (Paley / C_5^2: i -> i+1, i+2 mod 5; NO induced C_4 since tournament!)
    adj_t5 = [[0] * 5 for _ in range(5)]
    for i in range(5):
        adj_t5[i][(i + 1) % 5] = 1
        adj_t5[i][(i + 2) % 5] = 1
    tr_t5, ar_t5 = _fdf_from_oriented(adj_t5)
    cases.append(_make_case(
        "fdf_regular_tournament_5", "boundary_regular", blowup_to_tensor(5, tr_t5, ar_t5), [0.2] * 5,
        "Degree-regular FDF from regular 5-vertex tournament (p_arc = 4/5 > 2/3).",
    ))

    # 5g. Non-FDF3 unstructured maximal K_4^(3)-free 3-graphs on m = 7 and m = 9 (vertex-transitive / random)
    # Cyclic 7-vertex 3-graph: take difference triples avoiding K_4^3 (e.g. a maximal K4-free circulant on Z_7!)
    # Check diffs on Z_7: 5 orbits of triples under Z_7: {0,1,2}, {0,1,3}, {0,1,4}, {0,1,5}, {0,2,4}.
    # Orbit {0,1,2} + {0,1,4}: check K4-free! Let's deterministically pick a maximal circulant on Z_7!
    rng = random.Random(500)
    for m_rand, seed_tag in ((7, "non_fdf_7"), (9, "non_fdf_9")):
        all_t = list(itertools.combinations(range(m_rand), 3))
        rng.shuffle(all_t)
        chosen: list[tuple[int, int, int]] = []
        chosen_set: set[tuple[int, int, int]] = set()
        for a, b, c in all_t:
            ok = True
            for d in range(m_rand):
                if d in (a, b, c):
                    continue
                t1 = tuple(sorted((a, b, d)))
                t2 = tuple(sorted((a, c, d)))
                t3 = tuple(sorted((b, c, d)))
                if t1 in chosen_set and t2 in chosen_set and t3 in chosen_set:
                    ok = False
                    break
            if ok:
                chosen.append((a, b, c))
                chosen_set.add((a, b, c))
        cases.append(_make_case(
            seed_tag, "boundary_non_fdf", blowup_to_tensor(m_rand, chosen, []), [1.0 / m_rand] * m_rand,
            f"Unstructured maximal K_4^3-free 3-graph blow-up on m={m_rand} parts (no (2,1) arcs).",
        ))

    return cases
