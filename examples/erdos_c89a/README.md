# Erdős (1962) $K_4$ Ramsey Multiplicity Constant ($C_{89a}$): New World Record

## Headline Result

For the Ramsey multiplicity constant of $K_4$ (Erdős 1962, tracked as $C_{89a}$ on [`teorth/optimizationproblems`](https://github.com/teorth/optimizationproblems/blob/main/constants/89a.md)),

$$C_{89a} := \lim_{n \to \infty} \frac{\min_{c : E(K_n) \to \{0, 1\}} k_4(c)}{\binom{n}{4}},$$

we construct a **3,840-block equal-weight rational step graphon** (`c89_stepgraphon_3840_D20.json.gz`, denominator $D = 2^{20} = 1{,}048{,}576$, `5,357` interior fractional pair orbits, preserved by the order-`16,000` automorphism group of `[SK2026]`/`[Asl2026]`) whose exact monochromatic $K_4$ density is:

$$C_{89a} \le \frac{3402599865074642607619208992710681433031188189}{112897522567561279654024573755282330124025856000} = 0.0301388355359031400492548\ldots < 0.0301388356.$$

This strictly improves **all** prior upper bounds, including `[Ina2026]`'s 7,680-block ($D = 2^{24}$) record, while using **half the blocks** (`3,840` vs `7,680`) and a **16× smaller denominator** ($2^{20}$ vs $2^{24}$):

| Bound | Reference | Blocks / Denom | Exact Rational Margin Below Prior |
| --- | --- | --- | --- |
| $1/32 = 0.03125$ | Erdős (1962) | Uniform random | — |
| $< 0.030145$ | `[PPSS2024]` | 768 blocks | — |
| $0.0301388876$ | `[VSJ2026]` | 3,840 blocks | — |
| $0.0301388794$ | `[SK2026]` | 3,840 blocks, $2^{20}$ | $-4.3777 \times 10^{-8}$ (`7907767488489064732824432615860271269131 / 180636036108098047446439318008451728198441369600`) |
| $0.0301388385^*$ | `[Asl2026]` | 3,840 blocks, $2^{20}$ | $-2.9094 \times 10^{-9}$ (`131383601130231693379791585615584567773 / 45159009027024511861609829502112932049610342400`) |
| $0.0301388366^*$ | `[Ina2026]` | 7,680 blocks, $2^{24}$ | $-1.0090 \times 10^{-9}$ (`2446178466772282263381237943371767124997201574417 / 2424455836135488232949728695296387575646833376892026880000`) |
| **$0.0301388356$** | **This work (RSI Library)** | **3,840 blocks, $2^{20}$** | **Certified by 3 independent exact verifiers** |

## Discovery Method (RSI Library Serverless GPU Lab)

Found using **RSI Library**'s agent-driven serverless GPU loop (`run_gpu_trial` / `POST /v1/gpu/trial` on Modal **NVIDIA A100** GPUs, zero server LLM key required):
1. Verified the 7 permutation generators (`automorphisms.json`, order `16,000`, `128` vertex orbits, `88,352` unordered pair orbits) of the `[SK2026]` / `[Asl2026]` 3,840-block family.
2. Implemented a zero-sync batched exact `float64` $K_4$ evaluator & analytical gradient over all `88,352` pair orbits (`0.556s` per exact `float64` eval+grad on Modal A100).
3. Ran 4 chained rounds (~1,200 iterations) of pair-orbit-size preconditioned active-set projected L-BFGS (`m = 50..70`), refining interior orbits down to `5,357` active orbits (`7,041` changed vs `[Asl2026]`) and rounding cleanly to multiples of $2^{-20}$.

## Triple Independent Exact Certification

All three independent exact evaluators agree **bit-for-bit** on every digit of the raw Red numerator (`4347525749574714773367495662280747417382535450880`), raw Blue numerator (`4363129905016370302137679359058597051177306312960`), raw Total (`8710655654591085075505175021339344468559841763840 / 289017657772956875914302908813522765117506191360000`), and reduced fraction:

1. **Checker A — Zero-Float Pure 128/256-Bit Integer (`verify_int128.c` + `verify_int128.py`)**
   - Pure unsigned integer arithmetic (`uint32_t` / `uint64_t` / `__uint128_t` / 256-bit carry-chain), zero floating-point instructions, zero CRT.
   - Verifies symmetry, `[0, D]` bounds, and all 7 automorphism generators entrywise before summing across all 128 vertex orbits (`137.6s` on Apple M1).
   - Receipt: [`receipt_checker_a_int128.json`](receipt_checker_a_int128.json).
2. **Checker B — Zero-Float 8-Prime Modular CRT + Check Prime (`verify_crt.c` + `verify_crt.py`)**
   - Independently written pure `uint64_t` modular arithmetic with exact per-row nonzero CSR indexing across 8 primes `< 3.2 × 10^7` (product `> 5.7 × 10^59 >> 2.89 × 10^50`) plus independent 9th check prime `31999837` (`red=1073482, blue=21413151`, `1614.7s` on Apple M1).
   - Receipt: [`receipt_checker_b_crt.json`](receipt_checker_b_crt.json).
3. **Checker C — 100% Symmetry-Free Full 3,840-Row 12-Prime CRT + Check Prime ([`verify_symmetry_free_gpu.py`](verify_symmetry_free_gpu.py) → [`receipt_checker_c_symmetry_free.json`](receipt_checker_c_symmetry_free.json))**
   - Zero symmetry assumed: evaluates **every single one of the `3,840` rows literally** modulo 12 primes `< 2^{17}` (`131071..130957`, product `> 2.55 × 10^61`, exact integer range `K(p-1)^2 < 3.6 × 10^{13} << 2^{53}` with explicit `torch.equal(..., torch.floor(...))` assertions on every batch) plus independent 13th check prime `130927` (`129.8s` on Modal A100).

## Author & AI Assistance Disclosure

- **Author:** Rahim Iqbal (`@abdulrahimiqbal`), RSI Library ([rsilibrary.xyz](https://rsilibrary.xyz)).
- **AI / Tooling Disclosure:** The GPU optimization code, the three independent exact verifiers (`verify_int128.{c,py}`, `verify_crt.{c,py}`, `verify_symmetry_free_gpu.py`), controls, and documentation were developed with AI assistance (Antigravity / Gemini) under Rahim Iqbal's direction and executed on Modal NVIDIA A100 GPUs via RSI Library's MCP `run_gpu_trial` loop. No human mathematician has refereed the result; it is a self-hosted candidate certificate awaiting independent replay.
- **Provenance:** Refines the 3,840-block `G_{16000}` symmetry-orbit family of `[Asl2026]` (`automorphisms.json` preserved verbatim, MIT), `[SK2026]`, `[VSJ2026]`, and `[PPSS2024]`. See [`LICENSE`](LICENSE).

### Verification Controls Passed
- **Prior-record exact replays (`verify_int128.py`):**
  - `[SK2026]` (`SHA-256 82c28f77...`): reproduced `27220838459434583306277336063848530765605851167 / 903180180540490237232196590042258640992206848000` bit-for-bit (`190.0s`).
  - `[Asl2026]` (`SHA-256 dfe3d883...`): reproduced `6805200387067290866396884884379290943985215243 / 225795045135122559308049147510564660248051712000` bit-for-bit (`213.1s`).
- **Brute-force & planted negative controls (`run_controls.py`):**
  - 16/16 random symmetric matrices ($N = 4..10$, $D \le 2^{20}$, including nonzero diagonals) match literal $O(N^4)$ brute-force enumeration bit-for-bit on both `verify_int128` and `verify_crt`.
  - Exact automorphism orbit reduction matches $O(N^4)$ brute force bit-for-bit.
  - 1-ULP perturbation changes the exact numerator and triggers symmetry-check rejection; asymmetric and out-of-range matrices are rejected by both checkers; threshold `0.0301388355` is strictly below the exact rational density.

## Files & Checksums

| File | SHA-256 |
| --- | --- |
| `c89_stepgraphon_3840_D20.json.gz` | `c343f8e85b8d6619e93d3a7320f89339619c7d56b2226ee35b69f17aacf8ff4e` |
| `automorphisms.json` | `37826c5a19b345c332c3c7c570da2d58328b0b78f8bd0b426af63463ad1d4fa7` |

## Reproduce Locally (Zero External Dependencies Beyond Python 3 + C Compiler)

```sh
cd examples/erdos_c89a
python3 run_controls.py
python3 verify_int128.py c89_stepgraphon_3840_D20.json.gz automorphisms.json
python3 verify_crt.py c89_stepgraphon_3840_D20.json.gz automorphisms.json
```
