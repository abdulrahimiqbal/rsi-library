"""4-Gate Outer-Loop Prover-vs-Adversary Arena for Mathematical Proof-Discovery RSI.

Gate 1 (Extremal & Boundary Bank, CPU ~10ms):
  Tests candidate conjecture_margin(T, x, W, d, ops) >= 0 on ALL verified extremal 5/9
  families (Turán, Brown, Kostochka, asymmetric Kostochka) plus boundary K_4^3-free
  3-graphs. Measures exact tightness on all 5/9 families.

Gate 2 (Persistent Counterexample Bank, CPU ~5ms):
  Replays EVERY discrete counterexample ever discovered by prior GPU adversarial attacks.
  Kills weak conjectures in milliseconds with zero GPU cost!

Gate 3 (Serverless Modal NVIDIA A100/L4 Adversary, ~10-40s):
  Runs continuous differentiable 3-graphon optimization + discrete parallel-tempering
  search to refute the conjecture. Verified refutations are permanently added to the
  Counterexample Bank and Failure-Trap Ledger.

Gate 4 (Survivor Promotion):
  Conjectures surviving Gates 1-3 are promoted to SURVIVED_GPU in the ProofLedger as
  high-value candidate theorems ready for exact symbolic/Z3/flag-algebra proof.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

from .adversary_a100 import ModalAdversary, RefutationResult
from .extremal_bank import (
    HypergraphonCase,
    blowup_to_tensor,
    build_erdos500_bank,
    tensor_stats,
    verify_k4_free_blowup,
)
from .memory import ConjectureRecord, CounterexampleEntry, ProofLedger


class _LocalNumpyOps:
    """NumPy-backed local ops matching TorchOps API for fast Gate 1 & Gate 2 CPU checks."""

    def __init__(self, np_mod: Any):
        self.np = np_mod

    def einsum(self, eq: str, *args: Any) -> Any: return self.np.einsum(eq, *args)
    def sum(self, a: Any, axis: Any = None, keepdims: bool = False) -> Any:
        return self.np.sum(a, axis=axis, keepdims=keepdims)
    def mean(self, a: Any, axis: Any = None, keepdims: bool = False) -> Any:
        return self.np.mean(a, axis=axis, keepdims=keepdims)
    def max(self, a: Any, axis: Any = None) -> Any: return self.np.max(a, axis=axis)
    def min(self, a: Any, axis: Any = None) -> Any: return self.np.min(a, axis=axis)
    def abs(self, a: Any) -> Any: return self.np.abs(a)
    def sqrt(self, a: Any) -> Any: return self.np.sqrt(self.np.maximum(a, 0.0))
    def clamp(self, a: Any, lo: float | None = None, hi: float | None = None) -> Any:
        return self.np.clip(a, lo, hi)
    def relu(self, a: Any) -> Any: return self.np.maximum(a, 0.0)
    def exp(self, a: Any) -> Any: return self.np.exp(a)
    def log(self, a: Any) -> Any: return self.np.log(self.np.maximum(a, 1e-12))
    def matmul(self, a: Any, b: Any) -> Any: return a @ b
    def diag(self, a: Any) -> Any: return self.np.diag(a)
    def trace(self, a: Any) -> Any: return self.np.trace(a)
    def eye(self, n: int) -> Any: return self.np.eye(n, dtype=float)
    def ones(self, shape: Any) -> Any: return self.np.ones(shape, dtype=float)
    def zeros(self, shape: Any) -> Any: return self.np.zeros(shape, dtype=float)
    def where(self, c: Any, a: Any, b: Any) -> Any: return self.np.where(c, a, b)
    def eigvalsh(self, M: Any) -> Any: return self.np.linalg.eigvalsh(0.5 * (M + M.T))
    def outer(self, a: Any, b: Any) -> Any: return self.np.outer(a, b)
    def as_scalar(self, a: Any) -> float: return float(self.np.asarray(a).reshape(()))


class _PureArray:
    """Minimal zero-dependency tensor/matrix fallback when NumPy is not installed."""

    def __init__(self, data: Any):
        self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, tuple):
            cur: Any = self.data
            for k in idx:
                cur = cur[k]
            return _PureArray(cur) if isinstance(cur, list) else cur
        val = self.data[idx]
        return _PureArray(val) if isinstance(val, list) else val

    @property
    def T(self) -> "_PureArray":
        rows = len(self.data)
        cols = len(self.data[0])
        return _PureArray([[self.data[r][c] for r in range(rows)] for c in range(cols)])

    def _map(self, other: Any, fn: Any) -> "_PureArray":
        def rec(a: Any, b: Any) -> Any:
            if isinstance(a, list):
                if isinstance(b, list):
                    return [rec(x, y) for x, y in zip(a, b)]
                return [rec(x, b) for x in a]
            if isinstance(b, list):
                return [rec(a, y) for y in b]
            return fn(float(a), float(b))
        b_val = other.data if isinstance(other, _PureArray) else other
        return _PureArray(rec(self.data, b_val))

    def __add__(self, o: Any) -> "_PureArray": return self._map(o, lambda x, y: x + y)
    def __radd__(self, o: Any) -> "_PureArray": return self._map(o, lambda x, y: y + x)
    def __sub__(self, o: Any) -> "_PureArray": return self._map(o, lambda x, y: x - y)
    def __rsub__(self, o: Any) -> "_PureArray": return self._map(o, lambda x, y: y - x)
    def __mul__(self, o: Any) -> "_PureArray": return self._map(o, lambda x, y: x * y)
    def __rmul__(self, o: Any) -> "_PureArray": return self._map(o, lambda x, y: y * x)
    def __truediv__(self, o: Any) -> "_PureArray": return self._map(o, lambda x, y: x / y)
    def __rtruediv__(self, o: Any) -> "_PureArray": return self._map(o, lambda x, y: y / x)
    def __pow__(self, o: Any) -> "_PureArray": return self._map(o, lambda x, y: x ** y)
    def __rpow__(self, o: Any) -> "_PureArray": return self._map(o, lambda x, y: y ** x)
    def __neg__(self) -> "_PureArray": return self._map(0.0, lambda x, _: -x)
    def __matmul__(self, o: Any) -> Any: return _PurePythonOps().matmul(self, o)


class _PurePythonOps:
    """Zero-dependency pure-Python fallback ops for CI / stdlib-only environments."""

    def _flat(self, a: Any) -> list[float]:
        d = a.data if isinstance(a, _PureArray) else a
        if not isinstance(d, list):
            return [float(d)]
        out: list[float] = []
        for item in d:
            out.extend(self._flat(item))
        return out

    def _apply1(self, a: Any, fn: Any) -> Any:
        def rec(x: Any) -> Any:
            return [rec(i) for i in x] if isinstance(x, list) else fn(float(x))
        if isinstance(a, _PureArray):
            return _PureArray(rec(a.data))
        return rec(a)

    def sum(self, a: Any, axis: Any = None, keepdims: bool = False) -> Any:
        if axis is None:
            return sum(self._flat(a))
        d = a.data if isinstance(a, _PureArray) else a
        if isinstance(d, list) and d and isinstance(d[0], list) and not isinstance(d[0][0], list):
            n_r, n_c = len(d), len(d[0])
            ax = axis if axis >= 0 else 2 + axis
            if ax == 0:
                res = [sum(float(d[r][c]) for r in range(n_r)) for c in range(n_c)]
                return _PureArray([res] if keepdims else res)
            if ax == 1:
                res = [sum(float(v) for v in row) for row in d]
                return _PureArray([[v] for v in res] if keepdims else res)
        if isinstance(d, list) and d and not isinstance(d[0], list):
            s = sum(float(v) for v in d)
            return _PureArray([s]) if keepdims else s
        raise NotImplementedError("higher-rank axis reduction requires numpy locally")

    def mean(self, a: Any, axis: Any = None, keepdims: bool = False) -> float:
        fl = self._flat(a)
        return sum(fl) / max(1, len(fl))

    def max(self, a: Any, axis: Any = None) -> float: return max(self._flat(a))
    def min(self, a: Any, axis: Any = None) -> float: return min(self._flat(a))
    def abs(self, a: Any) -> Any: return self._apply1(a, abs)
    def sqrt(self, a: Any) -> Any: return self._apply1(a, lambda v: math.sqrt(max(0.0, v)))
    def clamp(self, a: Any, lo: float | None = None, hi: float | None = None) -> Any:
        def f(v: float) -> float:
            if lo is not None and v < lo: v = lo
            if hi is not None and v > hi: v = hi
            return v
        return self._apply1(a, f)
    def relu(self, a: Any) -> Any: return self._apply1(a, lambda v: v if v > 0.0 else 0.0)
    def exp(self, a: Any) -> Any: return self._apply1(a, math.exp)
    def log(self, a: Any) -> Any: return self._apply1(a, lambda v: math.log(max(1e-12, v)))
    def eye(self, n: int) -> _PureArray: return _PureArray([[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)])
    def ones(self, shape: Any) -> _PureArray:
        if isinstance(shape, int): return _PureArray([1.0] * shape)
        return _PureArray([[1.0] * shape[1] for _ in range(shape[0])])
    def zeros(self, shape: Any) -> _PureArray:
        if isinstance(shape, int): return _PureArray([0.0] * shape)
        return _PureArray([[0.0] * shape[1] for _ in range(shape[0])])
    def outer(self, a: Any, b: Any) -> _PureArray:
        va = a.data if isinstance(a, _PureArray) else a
        vb = b.data if isinstance(b, _PureArray) else b
        return _PureArray([[float(x) * float(y) for y in vb] for x in va])
    def matmul(self, a: Any, b: Any) -> Any:
        ma = a.data if isinstance(a, _PureArray) else a
        mb = b.data if isinstance(b, _PureArray) else b
        # Vector-vector dot product
        if not isinstance(ma[0], list) and not isinstance(mb[0], list):
            return sum(float(x) * float(y) for x, y in zip(ma, mb))
        # Matrix-vector product
        if isinstance(ma[0], list) and not isinstance(mb[0], list):
            return _PureArray([sum(float(ma[i][t]) * float(mb[t]) for t in range(len(mb))) for i in range(len(ma))])
        # Vector-matrix product
        if not isinstance(ma[0], list) and isinstance(mb[0], list):
            return _PureArray([sum(float(ma[t]) * float(mb[t][j]) for t in range(len(ma))) for j in range(len(mb[0]))])
        n, k, m = len(ma), len(ma[0]), len(mb[0])
        return _PureArray([[sum(float(ma[i][t]) * float(mb[t][j]) for t in range(k)) for j in range(m)] for i in range(n)])
    def trace(self, a: Any) -> float:
        m = a.data if isinstance(a, _PureArray) else a
        return sum(float(m[i][i]) for i in range(len(m)))
    def eigvalsh(self, M: Any) -> _PureArray:
        # Classical cyclic Jacobi symmetric eigensolver (exact, zero dependencies!)
        raw = M.data if isinstance(M, _PureArray) else M
        n = len(raw)
        A = [[0.5 * (float(raw[i][j]) + float(raw[j][i])) for j in range(n)] for i in range(n)]
        for _ in range(50 * n * n):
            p, q, mx = 0, 1, 0.0
            for i in range(n):
                for j in range(i + 1, n):
                    if abs(A[i][j]) > mx:
                        mx = abs(A[i][j]); p, q = i, j
            if mx < 1e-13:
                break
            diff = A[q][q] - A[p][p]
            if abs(A[p][q]) < 1e-30 * abs(diff):
                t = A[p][q] / diff
            else:
                phi = diff / (2.0 * A[p][q])
                t = 1.0 / (abs(phi) + math.sqrt(phi * phi + 1.0))
                if phi < 0: t = -t
            c = 1.0 / math.sqrt(1.0 + t * t)
            s = t * c
            tau = s / (1.0 + c)
            h = t * A[p][q]
            A[p][p] -= h; A[q][q] += h; A[p][q] = A[q][p] = 0.0
            for r in range(n):
                if r != p and r != q:
                    arp, arq = A[r][p], A[r][q]
                    A[r][p] = A[p][r] = arp - s * (arq + tau * arp)
                    A[r][q] = A[q][r] = arq + s * (arp - tau * arq)
        return _PureArray(sorted(A[i][i] for i in range(n)))
    def einsum(self, eq: str, *args: Any) -> Any:
        norm = eq.replace(" ", "")
        if norm == "ij,ik,jk,i,j,k->":
            G = args[0].data if isinstance(args[0], _PureArray) else args[0]
            x = args[3].data if isinstance(args[3], _PureArray) else args[3]
            n = len(x)
            return sum(G[i][j] * G[i][k] * G[j][k] * x[i] * x[j] * x[k] for i in range(n) for j in range(n) for k in range(n))
        if norm == "ij,j->ij":
            G = args[0].data if isinstance(args[0], _PureArray) else args[0]
            x = args[1].data if isinstance(args[1], _PureArray) else args[1]
            n = len(x)
            return _PureArray([[G[i][j] * x[j] for j in range(n)] for i in range(n)])
        raise NotImplementedError(f"Pure-Python einsum pattern {eq!r} requires numpy locally")
    def as_scalar(self, a: Any) -> float:
        return float(a.data if isinstance(a, _PureArray) else a)


def _get_local_ops() -> tuple[Any, bool]:
    try:
        import numpy as np  # type: ignore
        return _LocalNumpyOps(np), True
    except ImportError:
        return _PurePythonOps(), False


def compile_conjecture_fn(code: str) -> Any:
    ns: dict[str, Any] = {"math": math}
    exec(compile(code, "<conjecture>", "exec"), ns)
    fn = ns.get("conjecture_margin")
    if not callable(fn):
        raise ValueError("Conjecture code must define `def conjecture_margin(T, x, W, d, ops): ...`")
    return fn


def eval_local_case(fn: Any, T_list: list[list[list[float]]], x_list: list[float]) -> tuple[float, float, float]:
    """Evaluate conjecture_margin locally on (T, x); returns (margin, density, deg_spread)."""
    ops, has_np = _get_local_ops()
    dens, deg, W_list = tensor_stats(T_list, x_list)
    active_deg = [deg[i] for i, w in enumerate(x_list) if w > 1e-12]
    deg_spread = (max(active_deg) - min(active_deg)) if active_deg else 0.0
    if has_np:
        np = ops.np
        T_arr = np.asarray(T_list, dtype=np.float64)
        x_arr = np.asarray(x_list, dtype=np.float64)
        W_arr = np.asarray(W_list, dtype=np.float64)
        val = ops.as_scalar(fn(T_arr, x_arr, W_arr, float(dens), ops))
    else:
        val = ops.as_scalar(fn(_PureArray(T_list), _PureArray(x_list), _PureArray(W_list), float(dens), ops))
    return float(val), float(dens), float(deg_spread)


@dataclass
class ConjectureSpec:
    """Input specification for one outer-loop conjecture evaluation."""

    name: str
    track: str
    hypothesis: str
    code: str
    require_regular: bool = False
    parent_id: str | None = None


@dataclass
class EvaluationReport:
    """Full 4-gate evaluation report for one outer-loop trial."""

    record: ConjectureRecord
    extremal_margins: dict[str, float] = field(default_factory=dict)
    boundary_margins: dict[str, float] = field(default_factory=dict)
    gpu_result: RefutationResult | None = None


class OuterRSIArena:
    """Coordinates the 4-gate Prover-vs-GPU-Adversary outer loop."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        problem: str = "erdos500",
        adversary: ModalAdversary | None = None,
        bank: list[HypergraphonCase] | None = None,
    ):
        self.ledger = ProofLedger(workspace, problem=problem)
        self.bank = bank if bank is not None else build_erdos500_bank()
        self.adversary = adversary if adversary is not None else ModalAdversary()

    def evaluate_conjecture(
        self,
        spec: ConjectureSpec,
        *,
        run_gpu: bool = True,
        gpu: str = "A100",
        time_budget_sec: int = 45,
        margin_tol: float = 1e-5,
        regular_tol: float = 5e-3,
        seed: int = 2026,
    ) -> EvaluationReport:
        cid = self.ledger.next_id()
        try:
            fn = compile_conjecture_fn(spec.code)
        except Exception as exc:
            rec = ConjectureRecord(
                id=cid, parent_id=spec.parent_id, track=spec.track, name=spec.name,
                hypothesis=spec.hypothesis, require_regular=spec.require_regular, code=spec.code,
                status="ERROR", tight_on_5_9=False, extremal_max_abs=None,
                local_min_margin=None, bank_min_margin=None, gpu_min_margin=None,
                gpu_name=None, gpu_seconds=0.0, refuting_case=None,
                lesson=f"Conjecture code compile error: {exc}",
            )
            self.ledger.add_record(rec)
            return EvaluationReport(record=rec)

        # --- GATE 1: Extremal & Boundary Bank (CPU) ---
        ext_margins: dict[str, float] = {}
        bnd_margins: dict[str, float] = {}
        local_min = float("inf")
        refuter_local = None
        for case in self.bank:
            if spec.require_regular and not case.is_degree_regular:
                continue
            try:
                mg, _, _ = eval_local_case(fn, case.T, case.x)
            except Exception as exc:
                rec = ConjectureRecord(
                    id=cid, parent_id=spec.parent_id, track=spec.track, name=spec.name,
                    hypothesis=spec.hypothesis, require_regular=spec.require_regular, code=spec.code,
                    status="ERROR", tight_on_5_9=False, extremal_max_abs=None,
                    local_min_margin=None, bank_min_margin=None, gpu_min_margin=None,
                    gpu_name=None, gpu_seconds=0.0, refuting_case=case.name,
                    lesson=f"Local runtime error on {case.name}: {exc}",
                )
                self.ledger.add_record(rec)
                return EvaluationReport(record=rec, extremal_margins=ext_margins, boundary_margins=bnd_margins)
            if case.is_extremal_5_9:
                ext_margins[case.name] = mg
            else:
                bnd_margins[case.name] = mg
            if mg < local_min:
                local_min = mg
                refuter_local = case.name

        ext_max_abs = max((abs(v) for v in ext_margins.values()), default=float("inf"))
        tight_5_9 = bool(ext_margins) and ext_max_abs < 1e-4

        if local_min < -margin_tol:
            rec = ConjectureRecord(
                id=cid, parent_id=spec.parent_id, track=spec.track, name=spec.name,
                hypothesis=spec.hypothesis, require_regular=spec.require_regular, code=spec.code,
                status="REFUTED_LOCAL", tight_on_5_9=tight_5_9, extremal_max_abs=ext_max_abs,
                local_min_margin=local_min, bank_min_margin=None, gpu_min_margin=None,
                gpu_name=None, gpu_seconds=0.0, refuting_case=refuter_local,
                lesson=f"Refuted locally by {refuter_local} with margin={local_min:+.6e} (0 GPU-sec spent).",
                metrics={"extremal_margins": ext_margins, "boundary_margins": bnd_margins},
            )
            self.ledger.add_record(rec)
            return EvaluationReport(record=rec, extremal_margins=ext_margins, boundary_margins=bnd_margins)

        # --- GATE 2: Persistent Counterexample Bank Replay (CPU, 0 GPU-sec!) ---
        bank_min = float("inf")
        refuter_bank = None
        for entry in self.ledger.counterexamples:
            T_ce = blowup_to_tensor(entry.m, entry.triples, entry.arcs, entry.rec)
            mg, _, dspr = eval_local_case(fn, T_ce, entry.weights)
            if spec.require_regular and dspr > regular_tol:
                continue
            if mg < bank_min:
                bank_min = mg
                refuter_bank = entry.id

        if bank_min < -margin_tol:
            rec = ConjectureRecord(
                id=cid, parent_id=spec.parent_id, track=spec.track, name=spec.name,
                hypothesis=spec.hypothesis, require_regular=spec.require_regular, code=spec.code,
                status="REFUTED_BANK", tight_on_5_9=tight_5_9, extremal_max_abs=ext_max_abs,
                local_min_margin=local_min, bank_min_margin=bank_min, gpu_min_margin=None,
                gpu_name=None, gpu_seconds=0.0, refuting_case=refuter_bank,
                lesson=f"Refuted by stored Counterexample Bank witness {refuter_bank} (margin={bank_min:+.6e}, 0 GPU-sec).",
                metrics={"extremal_margins": ext_margins, "boundary_margins": bnd_margins},
            )
            self.ledger.add_record(rec)
            return EvaluationReport(record=rec, extremal_margins=ext_margins, boundary_margins=bnd_margins)

        if not run_gpu:
            rec = ConjectureRecord(
                id=cid, parent_id=spec.parent_id, track=spec.track, name=spec.name,
                hypothesis=spec.hypothesis, require_regular=spec.require_regular, code=spec.code,
                status="PROPOSED", tight_on_5_9=tight_5_9, extremal_max_abs=ext_max_abs,
                local_min_margin=local_min,
                bank_min_margin=(bank_min if math.isfinite(bank_min) else None),
                gpu_min_margin=None, gpu_name=None, gpu_seconds=0.0, refuting_case=None,
                lesson="Passed Gate 1 (extremal bank) and Gate 2 (counterexample bank); GPU attack skipped.",
                metrics={"extremal_margins": ext_margins, "boundary_margins": bnd_margins},
            )
            self.ledger.add_record(rec)
            return EvaluationReport(record=rec, extremal_margins=ext_margins, boundary_margins=bnd_margins)

        # --- GATE 3: Serverless Modal A100/L4 GPU Adversarial Refuter ---
        gpu_res = self.adversary.attack(
            spec.code,
            require_regular=spec.require_regular,
            regular_tol=regular_tol,
            gpu=gpu,
            time_budget_sec=time_budget_sec,
            seed=seed,
            margin_tol=margin_tol,
        )
        if not gpu_res.ok:
            rec = ConjectureRecord(
                id=cid, parent_id=spec.parent_id, track=spec.track, name=spec.name,
                hypothesis=spec.hypothesis, require_regular=spec.require_regular, code=spec.code,
                status="ERROR", tight_on_5_9=tight_5_9, extremal_max_abs=ext_max_abs,
                local_min_margin=local_min,
                bank_min_margin=(bank_min if math.isfinite(bank_min) else None),
                gpu_min_margin=None, gpu_name=gpu_res.gpu_name, gpu_seconds=gpu_res.gpu_seconds,
                refuting_case=None, lesson=f"GPU adversary error: {gpu_res.error}",
                metrics={"extremal_margins": ext_margins, "boundary_margins": bnd_margins},
            )
            self.ledger.add_record(rec)
            return EvaluationReport(record=rec, extremal_margins=ext_margins, boundary_margins=bnd_margins, gpu_result=gpu_res)

        if not gpu_res.survived and gpu_res.counterexample is not None:
            w = gpu_res.counterexample
            # Double-check margin on local CPU!
            T_w = blowup_to_tensor(int(w["m"]), w["triples"], w["arcs"], w.get("rec"))
            local_check_mg, exact_dens, dspr = eval_local_case(fn, T_w, w["weights"])
            ce_id = f"ce_{len(self.ledger.counterexamples) + 1:04d}"
            entry = CounterexampleEntry(
                id=ce_id,
                name=f"{spec.name}_gpu_ce",
                discovered_from=cid,
                m=int(w["m"]),
                triples=[list(map(int, t)) for t in w["triples"]],
                arcs=[list(map(int, a)) for a in w["arcs"]],
                rec=[int(r) for r in (w.get("rec") or [0] * int(w["m"]))],
                weights=[float(v) for v in w["weights"]],
                density=exact_dens,
                min_margin=local_check_mg,
            )
            added = self.ledger.add_counterexample(entry)
            rec = ConjectureRecord(
                id=cid, parent_id=spec.parent_id, track=spec.track, name=spec.name,
                hypothesis=spec.hypothesis, require_regular=spec.require_regular, code=spec.code,
                status="REFUTED_GPU", tight_on_5_9=tight_5_9, extremal_max_abs=ext_max_abs,
                local_min_margin=local_min,
                bank_min_margin=(bank_min if math.isfinite(bank_min) else None),
                gpu_min_margin=local_check_mg, gpu_name=gpu_res.gpu_name, gpu_seconds=gpu_res.gpu_seconds,
                refuting_case=ce_id,
                lesson=(
                    f"Refuted on {gpu_res.gpu_name} ({gpu_res.gpu_seconds:.1f}s) by verified K_4^3-free "
                    f"m={entry.m} witness {ce_id} (density={exact_dens:.5f}, deg_spread={dspr:.4f}, "
                    f"margin={local_check_mg:+.6e}); banked={added}."
                ),
                metrics={"extremal_margins": ext_margins, "boundary_margins": bnd_margins, "witness_m": entry.m},
            )
            self.ledger.add_record(rec)
            return EvaluationReport(record=rec, extremal_margins=ext_margins, boundary_margins=bnd_margins, gpu_result=gpu_res)

        # --- GATE 4: Survived GPU Adversary -> Promote Candidate Theorem! ---
        rec = ConjectureRecord(
            id=cid, parent_id=spec.parent_id, track=spec.track, name=spec.name,
            hypothesis=spec.hypothesis, require_regular=spec.require_regular, code=spec.code,
            status="SURVIVED_GPU", tight_on_5_9=tight_5_9, extremal_max_abs=ext_max_abs,
            local_min_margin=local_min,
            bank_min_margin=(bank_min if math.isfinite(bank_min) else None),
            gpu_min_margin=gpu_res.min_margin, gpu_name=gpu_res.gpu_name, gpu_seconds=gpu_res.gpu_seconds,
            refuting_case=None,
            lesson=(
                f"SURVIVED {gpu_res.gpu_name} adversarial attack ({gpu_res.gpu_seconds:.1f}s, "
                f"min_margin={gpu_res.min_margin:+.6e}, tight_on_5_9={tight_5_9}). Ready for exact symbolic/Z3/SDP proof!"
            ),
            metrics={"extremal_margins": ext_margins, "boundary_margins": bnd_margins},
        )
        self.ledger.add_record(rec)
        return EvaluationReport(record=rec, extremal_margins=ext_margins, boundary_margins=bnd_margins, gpu_result=gpu_res)
