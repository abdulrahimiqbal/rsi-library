"""Unit tests for rsi_library.outer_rsi (Outer-Loop Proof-Discovery RSI toolkit)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from rsi_library.outer_rsi import (
    ConjectureSpec,
    CounterexampleEntry,
    OuterRSIArena,
    ProofLedger,
    RefutationResult,
    build_erdos500_bank,
    get_seed_conjectures,
    verify_k4_free_blowup,
    verify_k4_free_tensor,
)
from rsi_library.outer_rsi.__main__ import main as cli_main


class _FakeAdversary:
    """Deterministic stub for ModalAdversary to test Gate 3 & Gate 4 without network/GPU."""

    def __init__(self, result: RefutationResult):
        self.result = result
        self.calls: list[dict] = []

    def attack(self, conjecture_code: str, **kwargs) -> RefutationResult:
        self.calls.append({"code": conjecture_code, **kwargs})
        return self.result


class TestOuterRSI(unittest.TestCase):
    def test_erdos500_bank_extremal_and_k4_free(self):
        bank = build_erdos500_bank()
        ext = [c for c in bank if c.is_extremal_5_9]
        self.assertGreaterEqual(len(ext), 5)
        names = {c.name for c in ext}
        for required in ("turan_3", "brown_6", "kostochka_12", "kostochka_18", "kostochka_asym_9"):
            self.assertIn(required, names)
        for case in bank:
            ok, msg = verify_k4_free_tensor(case.T, case.x)
            self.assertTrue(ok, f"{case.name} failed K4-free check: {msg}")
            if case.is_extremal_5_9:
                self.assertAlmostEqual(case.density, 5.0 / 9.0, places=9)
                self.assertTrue(case.is_degree_regular)

    def test_verify_k4_free_blowup_accepts_and_rejects(self):
        # Valid Turan 3-part
        ok, msg, dens = verify_k4_free_blowup(3, [(0, 1, 2)], [(0, 1), (1, 2), (2, 0)], [0, 0, 0], [1, 1, 1])
        self.assertTrue(ok, msg)
        self.assertAlmostEqual(dens, 5.0 / 9.0, places=12)

        # Reject K_4^3 clique
        ok, _, _ = verify_k4_free_blowup(
            4, [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)], [], [0, 0, 0, 0], [1, 1, 1, 1]
        )
        self.assertFalse(ok)

        # Reject 2-cycle in Gamma
        ok, _, _ = verify_k4_free_blowup(2, [], [(0, 1), (1, 0)], [0, 0], [1, 1])
        self.assertFalse(ok)

        # Reject out-star on an edge of H
        ok, _, _ = verify_k4_free_blowup(3, [(0, 1, 2)], [(0, 1), (0, 2)], [0, 0, 0], [1, 1, 1])
        self.assertFalse(ok)

        # Reject recursive copy on vertex with outgoing arc
        ok, _, _ = verify_k4_free_blowup(2, [], [(0, 1)], [1, 0], [1, 1])
        self.assertFalse(ok)

    def test_gate1_local_refutation_and_tightness(self):
        with tempfile.TemporaryDirectory() as td:
            fake_adv = _FakeAdversary(
                RefutationResult(True, True, 0.0, None, "FAKE-A100", 1.0, "")
            )
            arena = OuterRSIArena(td, adversary=fake_adv)

            # Deliberately false control (d <= 0.5) must be killed at Gate 1 with 0 GPU calls!
            rep_false = arena.evaluate_conjecture(
                ConjectureSpec(
                    name="false_half",
                    track="control",
                    hypothesis="False bound d <= 1/2",
                    code="def conjecture_margin(T, x, W, d, ops):\n    return 0.5 - d\n",
                ),
                run_gpu=True,
            )
            self.assertEqual(rep_false.record.status, "REFUTED_LOCAL")
            self.assertEqual(len(fake_adv.calls), 0)
            self.assertLess(rep_false.record.local_min_margin, -0.05)

            # Exact 5/9 target must pass Gate 1 with tight_on_5_9 == True and reach Gate 3 -> SURVIVED_GPU!
            rep_true = arena.evaluate_conjecture(
                ConjectureSpec(
                    name="target_5_9",
                    track="fourier-spectral",
                    hypothesis="Turan conjecture d <= 5/9",
                    code="def conjecture_margin(T, x, W, d, ops):\n    return (5.0 / 9.0) - d\n",
                ),
                run_gpu=True,
            )
            self.assertEqual(rep_true.record.status, "SURVIVED_GPU")
            self.assertTrue(rep_true.record.tight_on_5_9)
            self.assertEqual(len(fake_adv.calls), 1)

    def test_gate2_counterexample_bank_compounding(self):
        with tempfile.TemporaryDirectory() as td:
            # GPU discovers a valid discrete K_4^3-free witness (m=3 Turan with unbalanced x=[0.4,0.4,0.2])
            witness = {
                "m": 3,
                "triples": [[0, 1, 2]],
                "arcs": [[0, 1], [1, 2], [2, 0]],
                "rec": [0, 0, 0],
                "weights": [0.4, 0.4, 0.2],
                "density": 0.48,
                "deg_spread": 0.1,
                "margin": -0.05,
            }
            fake_adv = _FakeAdversary(
                RefutationResult(True, False, -0.05, witness, "FAKE-A100", 4.2, "")
            )
            arena = OuterRSIArena(td, adversary=fake_adv)

            # Conjecture that passes bank (say d <= 0.6) EXCEPT we craft one failing ONLY on [0.4,0.4,0.2]:
            # Specifically: 0.01 - (x_0 - 0.4)^2... wait: use 0.001 + sum((x_i - 0.4)^2) - 0.05?
            # Simpler: require min(x_i) <= 0.19 or max(x_i) >= 0.41 -> false at [0.4, 0.4, 0.2], true on all bank cases!
            # Bank has m=3 equal (max=0.333), m=6 equal, m=12, m=18, m=9, m=2 (max=0.667), unbalanced [0.5,0.3,0.2] (max=0.5)!
            # Check max(x) - 0.42: wait, on turan_3 max(x)=0.333. Better: (x_0 - 0.4)^2 + (x_1 - 0.4)^2 - 0.001 >= 0!
            code = (
                "def conjecture_margin(T, x, W, d, ops):\n"
                "    # Fails specifically near x = [0.4, 0.4, 0.2] on m=3\n"
                "    if len(x) == 3:\n"
                "        return (x[0] - 0.4)*(x[0] - 0.4) + (x[1] - 0.4)*(x[1] - 0.4) - 0.001\n"
                "    return 1.0\n"
            )
            r1 = arena.evaluate_conjecture(
                ConjectureSpec(name="conj_first", track="custom", hypothesis="test GPU refutation", code=code),
                run_gpu=True,
            )
            self.assertEqual(r1.record.status, "REFUTED_GPU")
            self.assertEqual(len(arena.ledger.counterexamples), 1)
            self.assertEqual(len(fake_adv.calls), 1)

            # Second trial with a similar conjecture MUST be killed immediately at Gate 2 with 0 GPU calls!
            r2 = arena.evaluate_conjecture(
                ConjectureSpec(name="conj_second", track="custom", hypothesis="test bank replay", code=code),
                run_gpu=True,
            )
            self.assertEqual(r2.record.status, "REFUTED_BANK")
            self.assertEqual(len(fake_adv.calls), 1)  # NO second GPU call!
            self.assertEqual(r2.record.gpu_seconds, 0.0)

            # Reload ProofLedger from disk and verify persistence
            reloaded = ProofLedger(td)
            self.assertEqual(len(reloaded.records), 2)
            self.assertEqual(len(reloaded.counterexamples), 1)
            summary = reloaded.prompt_summary()
            self.assertIn("REFUTED_BANK", summary)
            self.assertIn("Counterexample Bank: 1", summary)

    def test_cli_local_workflow(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(cli_main(["init", "--workspace", td, "--problem", "erdos500"]), 0)
            self.assertEqual(cli_main(["list-seeds"]), 0)
            self.assertEqual(cli_main(["run-seeds", "--workspace", td, "--local-only"]), 0)
            self.assertEqual(cli_main(["status", "--workspace", td, "--json"]), 0)
            ledger = ProofLedger(td)
            self.assertEqual(len(ledger.records), len(get_seed_conjectures()))
            # Control false seed must be refuted locally; BCL l2 and 5/9 target must pass local gates
            by_name = {r.name: r for r in ledger.records}
            self.assertEqual(by_name["control_false_half_density"].status, "REFUTED_LOCAL")
            self.assertEqual(by_name["bcl_2022_l2_codegree_bound"].status, "PROPOSED")
            self.assertEqual(by_name["turan_density_5_9_baseline"].status, "PROPOSED")
            self.assertTrue(by_name["turan_density_5_9_baseline"].tight_on_5_9)


if __name__ == "__main__":
    unittest.main()
