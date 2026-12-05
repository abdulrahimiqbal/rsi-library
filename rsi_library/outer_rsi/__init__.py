"""Outer-Loop Mathematical Proof-Discovery RSI toolkit for RSI Library.

Moves beyond inner-loop parameter optimization to outer-loop representation &
lemma discovery via a 4-gate Prover-vs-GPU-Adversary architecture:

1. Extremal & Boundary Arena (`extremal_bank.py`): tests candidate conjectures
   on exact extremal constructions (e.g. Turan, Brown, Kostochka, Fon-der-Flaass)
   and boundary K_4^(3)-free hypergraphs.
2. Persistent Counterexample & Failure-Trap Memory (`memory.py`): replays every
   previously discovered counterexample locally in milliseconds before spending
   GPU seconds, compounding intelligence across iterations.
3. Serverless Modal NVIDIA A100/L4 Adversarial Refuter (`adversary_a100.py`):
   runs continuous 3-graphon gradient attacks + discrete parallel-tempering
   attacks to refute candidate lemmas or promote surviving candidates.
4. Multi-Track Outer-Loop Arena & CLI (`tracks.py`, `arena.py`, `__main__.py`):
   supports Fourier/spectral SOS, direct oriented-graph extraction, inductive
   peeling potentials, and custom symbolic representations.
"""

from .adversary_a100 import ModalAdversary, RefutationResult, load_modal_client
from .arena import ConjectureSpec, EvaluationReport, OuterRSIArena
from .extremal_bank import HypergraphonCase, build_erdos500_bank, verify_k4_free_blowup, verify_k4_free_tensor
from .memory import ConjectureRecord, CounterexampleEntry, ProofLedger
from .tracks import SEED_CONJECTURES, get_seed_conjectures

__all__ = [
    "ConjectureRecord",
    "ConjectureSpec",
    "CounterexampleEntry",
    "EvaluationReport",
    "HypergraphonCase",
    "ModalAdversary",
    "OuterRSIArena",
    "ProofLedger",
    "RefutationResult",
    "SEED_CONJECTURES",
    "build_erdos500_bank",
    "get_seed_conjectures",
    "load_modal_client",
    "verify_k4_free_blowup",
    "verify_k4_free_tensor",
]
