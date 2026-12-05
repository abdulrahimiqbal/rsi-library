"""CLI entrypoint for Outer-Loop Mathematical Proof-Discovery RSI (`python -m rsi_library.outer_rsi` / `rsi-outer`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .arena import ConjectureSpec, OuterRSIArena
from .extremal_bank import build_erdos500_bank
from .memory import ProofLedger
from .tracks import get_seed_conjectures


def _cmd_init(args: argparse.Namespace) -> int:
    ledger = ProofLedger(args.workspace, problem=args.problem)
    ledger.save()
    bank = build_erdos500_bank()
    print(f"Initialized Outer-Loop RSI workspace at {ledger.workspace}")
    print(f"  Problem: {args.problem}")
    print(f"  Extremal 5/9 families loaded: {sum(1 for c in bank if c.is_extremal_5_9)}")
    print(f"  Boundary K_4^3-free cases   : {sum(1 for c in bank if not c.is_extremal_5_9)}")
    print(f"  Ledger path                 : {ledger.ledger_path}")
    print(f"  Counterexample bank path    : {ledger.bank_path}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    ledger = ProofLedger(args.workspace)
    if args.json:
        print(json.dumps(ledger.summary_dict(), indent=2))
    else:
        print(ledger.prompt_summary())
    return 0


def _cmd_list_seeds(args: argparse.Namespace) -> int:
    for c in get_seed_conjectures(args.track):
        print(f"- {c['name']} [{c['track']}] (require_regular={c['require_regular']}): {c['hypothesis']}")
    return 0


def _cmd_test_conjecture(args: argparse.Namespace) -> int:
    code = Path(args.file).read_text(encoding="utf-8")
    arena = OuterRSIArena(args.workspace, problem=args.problem)
    spec = ConjectureSpec(
        name=args.name or Path(args.file).stem,
        track=args.track,
        hypothesis=args.hypothesis or f"Conjecture loaded from {args.file}",
        code=code,
        require_regular=bool(args.require_regular),
        parent_id=args.parent_id,
    )
    report = arena.evaluate_conjecture(
        spec,
        run_gpu=not args.local_only,
        gpu=args.gpu,
        time_budget_sec=args.budget,
        regular_tol=args.regular_tol,
        seed=args.seed,
    )
    r = report.record
    print(f"[{r.id}] {r.name} ({r.track}) -> STATUS={r.status}")
    print(f"  tight_on_5_9={r.tight_on_5_9} (extremal_max_abs={r.extremal_max_abs})")
    print(f"  local_min={r.local_min_margin} | bank_min={r.bank_min_margin} | gpu_min={r.gpu_min_margin}")
    if r.gpu_name:
        print(f"  GPU={r.gpu_name} ({r.gpu_seconds:.2f}s)")
    print(f"  Lesson: {r.lesson}")
    if args.json:
        print(json.dumps({"id": r.id, "status": r.status, "tight_on_5_9": r.tight_on_5_9, "lesson": r.lesson, "metrics": r.metrics}, indent=2))
    return 0 if r.status != "ERROR" else 1


def _cmd_run_seeds(args: argparse.Namespace) -> int:
    arena = OuterRSIArena(args.workspace, problem=args.problem)
    seeds = get_seed_conjectures(args.track)
    print(f"Running {len(seeds)} seed conjectures on workspace {arena.ledger.workspace} (gpu={args.gpu if not args.local_only else 'LOCAL_ONLY'})...")
    for idx, c in enumerate(seeds):
        spec = ConjectureSpec(
            name=c["name"],
            track=c["track"],
            hypothesis=c["hypothesis"],
            code=c["code"],
            require_regular=bool(c["require_regular"]),
        )
        rep = arena.evaluate_conjecture(
            spec,
            run_gpu=not args.local_only,
            gpu=args.gpu,
            time_budget_sec=args.budget,
            seed=args.seed + idx,
        )
        r = rep.record
        print(f"  [{r.id}] {r.name:34s} | {r.status:14s} | tight5/9={str(r.tight_on_5_9):5s} | {r.lesson}")
    print()
    print(arena.ledger.prompt_summary())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rsi-outer",
        description="Outer-Loop Mathematical Proof-Discovery RSI (Prover vs. Modal GPU Adversary).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize an outer-loop RSI workspace and verify extremal bank.")
    p_init.add_argument("--workspace", default="./erdos500_outer", help="Workspace directory for ledger & counterexample bank.")
    p_init.add_argument("--problem", default="erdos500", help="Target problem identifier.")
    p_init.set_defaults(func=_cmd_init)

    p_st = sub.add_parser("status", help="Print outer-loop proof ledger summary and failure traps.")
    p_st.add_argument("--workspace", default="./erdos500_outer")
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=_cmd_status)

    p_ls = sub.add_parser("list-seeds", help="List built-in multi-track seed conjectures.")
    p_ls.add_argument("--track", default="all")
    p_ls.set_defaults(func=_cmd_list_seeds)

    p_tc = sub.add_parser("test-conjecture", help="Evaluate one conjecture file through all 4 Prover-vs-Adversary gates.")
    p_tc.add_argument("--workspace", default="./erdos500_outer")
    p_tc.add_argument("--problem", default="erdos500")
    p_tc.add_argument("--file", required=True, help="Python file defining `def conjecture_margin(T, x, W, d, ops): ...`")
    p_tc.add_argument("--name", default="")
    p_tc.add_argument("--track", default="custom", choices=["fourier-spectral", "orientation-extraction", "peeling-potential", "flag-inequality", "custom"])
    p_tc.add_argument("--hypothesis", default="")
    p_tc.add_argument("--parent-id", default=None)
    p_tc.add_argument("--require-regular", action="store_true", help="Restrict adversary & bank to degree-regular (extremal) 3-graphons.")
    p_tc.add_argument("--regular-tol", type=float, default=5e-3)
    p_tc.add_argument("--gpu", default="A100", choices=["T4", "L4", "A10G", "A100"])
    p_tc.add_argument("--budget", type=int, default=45)
    p_tc.add_argument("--seed", type=int, default=2026)
    p_tc.add_argument("--local-only", action="store_true", help="Run Gates 1 & 2 locally without invoking Modal GPU.")
    p_tc.add_argument("--json", action="store_true")
    p_tc.set_defaults(func=_cmd_test_conjecture)

    p_rs = sub.add_parser("run-seeds", help="Run the built-in multi-track seed conjectures to bootstrap the counterexample bank.")
    p_rs.add_argument("--workspace", default="./erdos500_outer")
    p_rs.add_argument("--problem", default="erdos500")
    p_rs.add_argument("--track", default="all")
    p_rs.add_argument("--gpu", default="L4", choices=["T4", "L4", "A10G", "A100"])
    p_rs.add_argument("--budget", type=int, default=35)
    p_rs.add_argument("--seed", type=int, default=2026)
    p_rs.add_argument("--local-only", action="store_true")
    p_rs.set_defaults(func=_cmd_run_seeds)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
