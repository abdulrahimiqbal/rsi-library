"""Persistent Outer-Loop ProofLedger: lineage, failure traps, and compounding counterexample bank."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import time
from typing import Any


@dataclass
class CounterexampleEntry:
    """Verified discrete K_4^(3)-free counterexample discovered by local search or GPU adversary."""

    id: str
    name: str
    discovered_from: str
    m: int
    triples: list[list[int]]
    arcs: list[list[int]]
    rec: list[int]
    weights: list[float]
    density: float
    min_margin: float
    created_at: float = field(default_factory=time.time)

    def signature(self) -> str:
        payload = json.dumps(
            {
                "m": self.m,
                "triples": sorted(tuple(sorted(t)) for t in self.triples),
                "arcs": sorted((a, b) for a, b in self.arcs),
                "rec": self.rec,
                "weights": [round(float(w), 4) for w in self.weights],
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class ConjectureRecord:
    """One outer-loop trial recording a proposed mathematical representation/lemma and verdict."""

    id: str
    parent_id: str | None
    track: str
    name: str
    hypothesis: str
    require_regular: bool
    code: str
    status: str  # PROPOSED | REFUTED_LOCAL | REFUTED_BANK | REFUTED_GPU | SURVIVED_GPU | PROVED_EXACT | ERROR
    tight_on_5_9: bool
    extremal_max_abs: float | None
    local_min_margin: float | None
    bank_min_margin: float | None
    gpu_min_margin: float | None
    gpu_name: str | None
    gpu_seconds: float
    refuting_case: str | None
    lesson: str
    metrics: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


class ProofLedger:
    """JSON-backed outer-loop RSI memory with automatic counterexample compounding."""

    def __init__(self, workspace: str | Path, problem: str = "erdos500"):
        self.workspace = Path(workspace).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.problem = problem
        self.ledger_path = self.workspace / "outer_rsi_ledger.json"
        self.bank_path = self.workspace / "counterexample_bank.json"
        self.records: list[ConjectureRecord] = []
        self.counterexamples: list[CounterexampleEntry] = []
        self._load()

    def _load(self) -> None:
        if self.ledger_path.exists():
            raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            self.problem = raw.get("problem", self.problem)
            self.records = [ConjectureRecord(**r) for r in raw.get("records", [])]
        if self.bank_path.exists():
            raw_b = json.loads(self.bank_path.read_text(encoding="utf-8"))
            self.counterexamples = [CounterexampleEntry(**c) for c in raw_b.get("counterexamples", [])]

    def save(self) -> None:
        tmp_l = self.ledger_path.with_suffix(".json.tmp")
        tmp_l.write_text(
            json.dumps(
                {
                    "problem": self.problem,
                    "updated_at": time.time(),
                    "record_count": len(self.records),
                    "records": [asdict(r) for r in self.records],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        tmp_l.replace(self.ledger_path)

        tmp_b = self.bank_path.with_suffix(".json.tmp")
        tmp_b.write_text(
            json.dumps(
                {
                    "problem": self.problem,
                    "updated_at": time.time(),
                    "counterexample_count": len(self.counterexamples),
                    "counterexamples": [asdict(c) for c in self.counterexamples],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        tmp_b.replace(self.bank_path)

    def next_id(self) -> str:
        return f"conj_{len(self.records) + 1:04d}"

    def add_record(self, rec: ConjectureRecord) -> ConjectureRecord:
        self.records.append(rec)
        self.save()
        return rec

    def add_counterexample(self, entry: CounterexampleEntry) -> bool:
        """Persist a newly discovered verified counterexample if not already in the bank."""
        sig = entry.signature()
        existing = {c.signature() for c in self.counterexamples}
        if sig in existing:
            return False
        self.counterexamples.append(entry)
        self.save()
        return True

    def survivors(self) -> list[ConjectureRecord]:
        return [r for r in self.records if r.status in ("SURVIVED_GPU", "PROVED_EXACT")]

    def traps(self, limit: int = 12) -> list[ConjectureRecord]:
        refuted = [r for r in self.records if r.status.startswith("REFUTED")]
        return refuted[-limit:]

    def total_gpu_seconds(self) -> float:
        return sum(float(r.gpu_seconds or 0.0) for r in self.records)

    def summary_dict(self) -> dict[str, Any]:
        by_status: dict[str, int] = {}
        by_track: dict[str, int] = {}
        for r in self.records:
            by_status[r.status] = by_status.get(r.status, 0) + 1
            by_track[r.track] = by_track.get(r.track, 0) + 1
        return {
            "problem": self.problem,
            "workspace": str(self.workspace),
            "total_trials": len(self.records),
            "survivors": len(self.survivors()),
            "counterexample_bank_size": len(self.counterexamples),
            "total_gpu_seconds": round(self.total_gpu_seconds(), 2),
            "by_status": by_status,
            "by_track": by_track,
        }

    def prompt_summary(self) -> str:
        """Render a compact outer-loop context brief for autonomous /goal proposers."""
        s = self.summary_dict()
        lines = [
            f"=== Outer-Loop Proof-Discovery RSI Status ({s['problem']}) ===",
            f"Workspace: {s['workspace']}",
            f"Trials: {s['total_trials']} | GPU Survivors: {s['survivors']} | "
            f"Counterexample Bank: {s['counterexample_bank_size']} | GPU-sec: {s['total_gpu_seconds']}",
            f"Status breakdown: {s['by_status']} | Tracks: {s['by_track']}",
        ]
        surv = self.survivors()
        if surv:
            lines.append("\n[SURVIVING CANDIDATE THEOREMS / LEMMAS]")
            for r in surv[-10:]:
                lines.append(
                    f"  - {r.id} [{r.track}] {r.name} (regular={r.require_regular}, "
                    f"tight_5_9={r.tight_on_5_9}, gpu_min={r.gpu_min_margin}): {r.hypothesis}"
                )
        traps = self.traps(limit=10)
        if traps:
            lines.append("\n[RECENT REFUTATIONS & FAILURE TRAPS (AVOID REPEATING)]")
            for r in traps:
                lines.append(
                    f"  - {r.id} [{r.track}] {r.name} -> {r.status} via {r.refuting_case}: {r.lesson}"
                )
        if self.counterexamples:
            lines.append(f"\n[COUNTEREXAMPLE BANK: {len(self.counterexamples)} verified K4^3-free witnesses]")
            for c in self.counterexamples[-6:]:
                lines.append(
                    f"  - {c.id} (from {c.discovered_from}): m={c.m}, |E3|={len(c.triples)}, "
                    f"|G2|={len(c.arcs)}, density={c.density:.6f}"
                )
        return "\n".join(lines)
