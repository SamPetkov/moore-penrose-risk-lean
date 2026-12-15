# Lean 4 formalization and scripts for counterexamples to uniform Frobenius risk dominance of transformed Moore–Penrose precision estimators

Companion repository for the preprint *Counterexamples to Uniform Frobenius Risk Dominance for
Transformed Moore–Penrose Precision Estimators* (Samuil Petkov).

<!-- mathematical-illustration -->
## Can one estimate of the inverse covariance keep up with every benchmark?

Imagine measuring 18 variables on just nine samples. You want the **precision matrix**, the inverse of the population covariance. The sample covariance has no inverse, so you start with its Moore–Penrose pseudoinverse. Two populations can produce exactly the same observations, yet their precision matrices are $I$ and $8I/9$. A constant benchmark chosen separately for each population can get either answer exactly. A single rule has to decide from the data.

The paper constructs bounded noise laws that change with sample size. As the dimension and sample size grow in a ratio tending to a constant above one, no transformation can make its worst-case excess **expected total squared error** vanish. This holds against linear shrinkage and scaled ridge for the scale mixture, and against arbitrary constant matrices for independent entries. The unscaled ridge question remains open here.

![Mirrored distributions of squared observations shift by one level when variance increases from 1 to 9/8.](docs/intuition/motion.gif)

For the paper’s nine-sample scale mixture, the highlighted level compares one observation under both laws, with 81.4% overlap obtained by summing the smaller probability at every level.

[Reproduce the animation](docs/intuition/make_motion.py)
<!-- /mathematical-illustration -->

## Contents

| File | What it is |
|---|---|
| `Proof.lean` | Self-contained Lean 4 formalization (3,860 lines). SHA-256 `01f827d105b63e4c35d8dc3a2bd44f35e23f99d1f6b2a5a39f0ccda8821ae65d`, as cited in the paper. |
| `CheckAxioms.lean` | Prints the axioms used by the main theorem. |
| `scripts/scout.py`, `scripts/explore.py` | Exploratory Python scripts described in Section 6.3 of the paper (not formally verified; they play no logical role in the proofs). |
| `lakefile.toml`, `lake-manifest.json`, `lean-toolchain` | Lean 4.27.0 with Mathlib `v4.27.0` (commit `a3a10db0e9d66acbebf76c5e6a135066525ac900`). |

## Main theorem

`SolveAll.MoorePenroseUniformRiskDominance.main_disproof` states Corollary 1.3 of the paper: for
every `c > 1`, every `p : ℕ → ℕ` with `p n / n → c`, and every `0 < m < M_hi`, no sequence of maps
`T n : Matrix (Fin (p n)) (Fin (p n)) ℝ → Matrix (Fin (p n)) (Fin (p n)) ℝ` achieves uniform
Frobenius risk dominance over the spectral class `m • 1 ⪯ Σ ⪯ M_hi • 1` in any of four settings:
the scale-mixture noise model `ellipticalNoiseModel p` against linear shrinkage `α S⁺ + β I`,
against linear shrinkage with `α > 0`, and against scaled ridge `α (S + λ I)⁻¹` with `α, λ > 0`;
and the independent-entries noise model `iidEntryNoiseModel p` against constant estimators.
The quantitative bounds behind it (Theorems 1.1 and 1.2 of the paper) are
`elliptical_nonasymptotic_lower_bound`, `disproof_verbatim_elliptical_all_benchmarks`,
`iid_entry_nonasymptotic_assouad_bound` and `disproof_iid_entries_unrestricted`.

Both noise models are explicit finite triangular arrays whose law depends on `n`. The result does
not cover other noise laws, the unscaled ridge family `(S + λ I)⁻¹`, or linear shrinkage under
independent entries (Remark 1.4 of the paper).

The file defines its own positive-(semi)definiteness predicates, the unique positive-definite square
root, the unique Moore–Penrose pseudoinverse (with its Tikhonov approximation) and finite
probability spaces, on top of Mathlib's linear algebra, instead of using Mathlib's measure-theory
and probability libraries. Not formalized: the Borel-measurability statements, the extension to
benchmark classes containing the constant estimators, Section 1.2 and Remark 1.4 of the paper, and
the Python scripts.

## Checking

```
lake exe cache get
lake build
lake env lean CheckAxioms.lean
```

Expected axiom output: `[propext, Classical.choice, Quot.sound]`. The file contains no `sorry`,
`admit`, `axiom`, `native_decide`, `implemented_by` or `extern` (the word `sorry` appears only in
the header comment, which states that none is used).

## AI use

The formalization, scripts and paper were produced by Google Gemini 4 Neon (via Google Antigravity
agents) under the author's direction; Anthropic Claude (Claude Opus 5.5) was used for read-only
audits and for applying the resulting corrections. See the AI-use statement in the paper.

## Changes from the pipeline's original file

Only comment lines of `Proof.lean` were edited (2026-12-09): the header and docstrings were corrected to match the paper. No Lean code changed. The pipeline's original file had SHA-256 `7d96f6bdfb09d0ecc360e058a83cf90248dce0e4886210fe29b6275808812c39`.
