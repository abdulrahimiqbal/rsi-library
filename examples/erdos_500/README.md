# Erdős Problem #500 (Turán's Tetrahedron Problem) — New Verified Upper Bound & Outer-Loop RSI Suite

## Verified Exact Upper Bound (`M7+`)

$$\pi(K_4^{(3)}) \;\le\; \frac{44979608298718469}{80640000000000000} \;=\; 0.5577828410059329\dots$$

| Benchmark | Exact Rational Bound | Decimal | Delta vs Oct 2026 |
| --- | --- | --- | --- |
| Baber (2012) | — | `0.5615000000` | `+3.711e-3` |
| Jeong–Park–Im–Lee–Yang (Oct 2, 2026, `arXiv:2609.27495v2`) | `14993367693127837 / 26880000000000000` | `0.557788976678863` | `0` (baseline) |
| **RSI Library `M7+` (Dec 2026, this package)** | **`44979608298718469 / 80640000000000000`** | **`0.557782841005933`** | **`-6.135673e-6`** |
| Turán Conjecture (1941, lower bound) | `5 / 9` | `0.555555555555556` | — |

### What Is New
- Extends `M7-all5-32` (32 seven-vertex flag-algebra PSD blocks + scalar degree-stationarity $S = 0$) with **40 linearly independent exact 7-vertex higher-root degree-stationarity equalities**:
  - $E_F = \llbracket F \cdot (d_0 - d_1) \rrbracket_5 = 0$ for 5-vertex labeled flags $F$ (denominator $2520 \mid 5040$)
  - $D_H = \llbracket H \cdot (d_0 - \pi^{\sigma_4}(\rho)) \rrbracket_4 = 0$ for 4-vertex labeled flags $H$ (denominator $2520 \mid 5040$)
- All **774 integer factor rows** across all 32 blocks ($Q_b = F_b^\top F_b \succeq 0$, scale $M = 16{,}000{,}000$, common denominator $5040 \cdot M^2$) were scanned across **all 13,051,375 raw 7-vertex $K_4^{(3)}$-free extensions** in overflow-free `__int128` arithmetic (`m7_plus_oracle.cpp`) and cross-audited bit-for-bit against an independent zero-dependency pure-Python `fractions.Fraction` verifier (`verify_certificate.py`).

### Reproduce Verification Locally (Zero Dependencies)
```bash
python3 examples/erdos_500/verify_certificate.py
```

---

## Launching the Outer-Loop Proof-Discovery RSI Moonshot (`rsi-outer`)

To attack the remaining `0.002227` gap to exact $5/9$ via **Prover-vs-GPU-Adversary Outer-Loop RSI** across Fourier/spectral SOS, direct oriented-graph extraction, and inductive peeling potentials:

```bash
# 1. Initialize the persistent ProofLedger and verify the exact 5/9 extremal bank
python3 -m rsi_library.outer_rsi init --problem erdos500 --workspace ./erdos500_outer

# 2. Bootstrap the Counterexample Bank with built-in multi-track seeds on Modal A100
python3 -m rsi_library.outer_rsi run-seeds --workspace ./erdos500_outer --gpu A100 --budget 35

# 3. Test any newly proposed mathematical conjecture file against all 4 gates
python3 -m rsi_library.outer_rsi test-conjecture \
  --workspace ./erdos500_outer \
  --file ./my_conjecture.py \
  --track fourier-spectral \
  --gpu A100 \
  --hypothesis "Your mathematical hypothesis"

# 4. Inspect surviving theorems, counterexample bank, and failure traps
python3 -m rsi_library.outer_rsi status --workspace ./erdos500_outer
```
