/-
Copyright 2026 Samuil Petkov. Released under the Apache License 2.0 (see LICENSE).
Formalization of SolveAll Problem:
  "Uniform risk dominance of transformed Moore-Penrose estimators"
  Upstream statement:
    uniform-risk-dominance-of-transformed-moore-penrose-estimators.md
  Primary literature context:
    Taras Bodnar and Nestor Parolya, "Reviving pseudo-inverses: Asymptotic properties of
    large dimensional Moore-Penrose and ridge-type inverses with applications",
    The Annals of Statistics 54(2):1053-1079 (2026), arXiv:2403.15792v2.

Main results proved with zero `sorry` and zero custom axioms:
  1. Exact, choice-independent matrix infrastructure:
     - `IsPosSemidef`, `IsPosDef`, `InSpectralBounds`, `InSpectralClass`: exact symmetric
       positive-(semi)definiteness and uniform spectral bounds `m I ⪯ Σ_n ⪯ M I` (with
       verification that every real eigenvalue lies in `[m, M]`).
     - `posDefSqrt`: unique symmetric positive-definite square root `Σ^{1/2}` (constructed
       via contractive quadratic iteration `Y_{k+1} = (E + Y_k^2)/2`, with global uniqueness
       via `tr(X (B₂ X + X B₁)) = 0` and exact diagonal/scalar evaluations).
     - `moorePenrose`: unique Moore-Penrose pseudoinverse `A†` on all real square matrices
       (constructed via orthogonal complement decompositions `ℝ^p = ker A ⊕ (ker A)^⊥` and
       `ℝ^p = range A ⊕ (range A)^⊥`), verified against all four Penrose axioms, global
       uniqueness, involution `(A†)† = A`, exact Tikhonov limit `(Aᵀ A + (k+1)⁻¹ I)⁻¹ Aᵀ → A†`,
       and Baire-class-1 regularity (pointwise limit of continuous maps).
     - `sampleCov`: sample covariance `S_n = (1/n) ∑ X_i X_iᵀ` with PSD and deterministic
       singularity `det S_n = 0` whenever `p > n`.
  2. Route A (Verbatim elliptical model vs. canonical linear shrinkage `B_lin`, strictly
     positive linear shrinkage `B_lin⁺`, and strictly positive scaled ridge `B_ridge_scaled`,
     for every `c > 1`, `p_n / n → c`, and `0 < m < M`):
     Explicit non-asymptotic Le Cam / Bhattacharyya lower bound with positive limit
     `c / (64 * m²)`, disproving uniform risk dominance for ALL transformations `(T_n)`.
  3. Route B1 (Tightened i.i.d. scalar-entry model with mutually independent entries across
     both observations `i ∈ Fin n` and coordinates `j ∈ Fin p_n` vs. unrestricted benchmark
     class `B`, for every `c > 1`, `p_n / n → c`, and `0 < m < M`):
     Explicit non-asymptotic Assouad hypercube lower bound with positive limit
     `c / (4 * (m + M)²)`, disproving uniform risk dominance even under Bodnar-Parolya's
     independent-entries assumption.
-/

import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Adjugate
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.LinearAlgebra.Matrix.Diagonal
import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.LinearAlgebra.Dimension.Free
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.Data.Real.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Real.Archimedean
import Mathlib.Data.ENNReal.Basic
import Mathlib.Data.ENNReal.Real
import Mathlib.Topology.MetricSpace.Basic
import Mathlib.Topology.Compactness.Compact
import Mathlib.Topology.Order.Compact
import Mathlib.Topology.Order.Real
import Mathlib.Topology.Instances.ENNReal.Lemmas
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Order.LiminfLimsup
import Mathlib.Data.Nat.Choose.Sum
import Mathlib.Data.Nat.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr

set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace SolveAll.MoorePenroseUniformRiskDominance

open scoped BigOperators Matrix ENNReal NNReal
open Matrix Filter Topology

local instance instTopologicalSpaceMatrix {p : ℕ} :
    TopologicalSpace (Matrix (Fin p) (Fin p) ℝ) :=
  Pi.topologicalSpace

local instance instContinuousAddMatrix {p : ℕ} :
    ContinuousAdd (Matrix (Fin p) (Fin p) ℝ) :=
  Pi.continuousAdd

local instance instContinuousSMulMatrix {p : ℕ} :
    ContinuousSMul ℝ (Matrix (Fin p) (Fin p) ℝ) :=
  ⟨continuous_pi fun i => continuous_pi fun j =>
    continuous_fst.mul ((continuous_apply j).comp ((continuous_apply i).comp continuous_snd))⟩

local instance instT2SpaceMatrix {p : ℕ} :
    T2Space (Matrix (Fin p) (Fin p) ℝ) :=
  Pi.t2Space

/-! ### Section 1: Frobenius Norm, Positive-Definite Square Root, Moore-Penrose Pseudoinverse, and Sample Covariance -/

/-- Squared Frobenius norm `‖A‖_F^2 = ∑ i, ∑ j, (A i j)^2`. -/
def frobSq {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) : ℝ :=
  ∑ i : Fin p, ∑ j : Fin p, (A i j) ^ 2

lemma frobSq_nonneg {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) : 0 ≤ frobSq A :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

@[simp]
lemma frobSq_zero {p : ℕ} : frobSq (0 : Matrix (Fin p) (Fin p) ℝ) = 0 := by
  simp [frobSq]

lemma frobSq_eq_trace_transpose_mul {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) :
    frobSq A = (Aᵀ * A).trace := by
  simp only [frobSq, Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply, sq]
  rw [Finset.sum_comm]

lemma frobSq_smul {p : ℕ} (c : ℝ) (A : Matrix (Fin p) (Fin p) ℝ) :
    frobSq (c • A) = c ^ 2 * frobSq A := by
  simp only [frobSq, Matrix.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum]

lemma frobSq_diagonal {p : ℕ} (d : Fin p → ℝ) :
    frobSq (Matrix.diagonal d) = ∑ i : Fin p, (d i) ^ 2 := by
  simp only [frobSq, Matrix.diagonal_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_eq_single i]
  · simp
  · intro j _ hji
    simp [Ne.symm hji]
  · intro hi; exact (hi (Finset.mem_univ i)).elim

lemma frobSq_smul_one {p : ℕ} (s : ℝ) :
    frobSq (s • (1 : Matrix (Fin p) (Fin p) ℝ)) = (p : ℝ) * s ^ 2 := by
  have h : s • (1 : Matrix (Fin p) (Fin p) ℝ) = Matrix.diagonal (fun _ : Fin p => s) := by
    ext i j
    simp [Matrix.diagonal_apply, Matrix.one_apply]
  rw [h, frobSq_diagonal]
  simp

lemma sum_diag_sq_le_frobSq {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) :
    ∑ i : Fin p, (A i i) ^ 2 ≤ frobSq A := by
  unfold frobSq
  refine Finset.sum_le_sum fun i _ => ?_
  exact Finset.single_le_sum (fun j _ => sq_nonneg (A i j)) (Finset.mem_univ i)

/-- Symmetric positive semidefinite real square matrix. -/
def IsPosSemidef {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) : Prop :=
  Aᵀ = A ∧ ∀ x : Fin p → ℝ, 0 ≤ dotProduct x (A *ᵥ x)

/-- Symmetric positive definite real square matrix. -/
def IsPosDef {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) : Prop :=
  Aᵀ = A ∧ ∀ x : Fin p → ℝ, x ≠ 0 → 0 < dotProduct x (A *ᵥ x)

lemma IsPosDef.isPosSemidef {p : ℕ} {A : Matrix (Fin p) (Fin p) ℝ} (hA : IsPosDef A) :
    IsPosSemidef A :=
  ⟨hA.1, fun x => by
    by_cases hx : x = 0
    · simp [hx]
    · exact (hA.2 x hx).le⟩

lemma IsPosSemidef.add_isPosDef {p : ℕ} {A B : Matrix (Fin p) (Fin p) ℝ}
    (hA : IsPosSemidef A) (hB : IsPosDef B) : IsPosDef (A + B) := by
  refine ⟨by rw [Matrix.transpose_add, hA.1, hB.1], fun x hx => ?_⟩
  rw [Matrix.add_mulVec, dotProduct_add]
  exact add_pos_of_nonneg_of_pos (hA.2 x) (hB.2 x hx)

lemma IsPosSemidef.add {p : ℕ} {A B : Matrix (Fin p) (Fin p) ℝ}
    (hA : IsPosSemidef A) (hB : IsPosSemidef B) : IsPosSemidef (A + B) := by
  refine ⟨by rw [Matrix.transpose_add, hA.1, hB.1], fun x => ?_⟩
  rw [Matrix.add_mulVec, dotProduct_add]
  exact add_nonneg (hA.2 x) (hB.2 x)

lemma IsPosSemidef.smul {p : ℕ} {A : Matrix (Fin p) (Fin p) ℝ} {c : ℝ}
    (hA : IsPosSemidef A) (hc : 0 ≤ c) : IsPosSemidef (c • A) := by
  refine ⟨by rw [Matrix.transpose_smul, hA.1], fun x => ?_⟩
  rw [Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
  exact mul_nonneg hc (hA.2 x)

lemma isPosSemidef_transpose_mul_self {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) :
    IsPosSemidef (Aᵀ * A) := by
  refine ⟨by rw [Matrix.transpose_mul, Matrix.transpose_transpose], fun x => ?_⟩
  rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose,
    Matrix.transpose_transpose]
  unfold dotProduct
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg _

lemma isPosSemidef_vecMulVec_self {p : ℕ} (u : Fin p → ℝ) :
    IsPosSemidef (Matrix.vecMulVec u u) := by
  refine ⟨?_, fun x => ?_⟩
  · ext i j; simp [Matrix.vecMulVec_apply, mul_comm]
  · have hcalc : dotProduct x (Matrix.vecMulVec u u *ᵥ x) = (dotProduct u x) ^ 2 := by
      simp only [dotProduct, Matrix.mulVec, Matrix.vecMulVec_apply, sq]
      calc ∑ i : Fin p, x i * ∑ j : Fin p, u i * u j * x j
          = ∑ i : Fin p, (u i * x i) * ∑ j : Fin p, u j * x j := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [Finset.mul_sum, Finset.mul_sum]
              refine Finset.sum_congr rfl fun j _ => by ring
        _ = (∑ i : Fin p, u i * x i) * (∑ j : Fin p, u j * x j) := (Finset.sum_mul _ _ _).symm
    rw [hcalc]
    exact sq_nonneg _

lemma isPosSemidef_sum {p : ℕ} {ι : Type*} (s : Finset ι) (f : ι → Matrix (Fin p) (Fin p) ℝ)
    (hf : ∀ i ∈ s, IsPosSemidef (f i)) : IsPosSemidef (∑ i ∈ s, f i) := by
  classical
  induction s using Finset.induction_on with
  | empty =>
      refine ⟨by simp, fun x => by simp⟩
  | @insert a s ha ih =>
      rw [Finset.sum_insert ha]
      exact (hf a (Finset.mem_insert_self a s)).add
        (ih fun i hi => hf i (Finset.mem_insert_of_mem hi))

lemma isPosSemidef_diagonal {p : ℕ} {d : Fin p → ℝ} (hd : ∀ i, 0 ≤ d i) :
    IsPosSemidef (Matrix.diagonal d) := by
  refine ⟨Matrix.diagonal_transpose d, fun x => ?_⟩
  simp only [dotProduct, Matrix.mulVec_diagonal]
  refine Finset.sum_nonneg fun i _ => ?_
  have : x i * (d i * x i) = d i * (x i) ^ 2 := by ring
  rw [this]
  exact mul_nonneg (hd i) (sq_nonneg _)

lemma isPosDef_diagonal {p : ℕ} {d : Fin p → ℝ} (hd : ∀ i, 0 < d i) :
    IsPosDef (Matrix.diagonal d) := by
  refine ⟨Matrix.diagonal_transpose d, fun x hx => ?_⟩
  have hex : ∃ i : Fin p, x i ≠ 0 := by
    by_contra h; push_neg at h; exact hx (funext h)
  obtain ⟨i₀, hi₀⟩ := hex
  simp only [dotProduct, Matrix.mulVec_diagonal]
  refine Finset.sum_pos' (fun i _ => ?_) ⟨i₀, Finset.mem_univ i₀, ?_⟩
  · have : x i * (d i * x i) = d i * (x i) ^ 2 := by ring
    rw [this]; exact mul_nonneg (hd i).le (sq_nonneg _)
  · have : x i₀ * (d i₀ * x i₀) = d i₀ * (x i₀) ^ 2 := by ring
    rw [this]; exact mul_pos (hd i₀) (sq_pos_of_ne_zero hi₀)

lemma isPosDef_smul_one {p : ℕ} {s : ℝ} (hs : 0 < s) :
    IsPosDef (s • (1 : Matrix (Fin p) (Fin p) ℝ)) := by
  have hdiag : s • (1 : Matrix (Fin p) (Fin p) ℝ) = Matrix.diagonal (fun _ : Fin p => s) := by
    ext i j; simp [Matrix.diagonal_apply, Matrix.one_apply]
  rw [hdiag]
  exact isPosDef_diagonal fun _ => hs

lemma IsPosDef.isUnit_det {p : ℕ} {A : Matrix (Fin p) (Fin p) ℝ} (hA : IsPosDef A) :
    IsUnit A.det := by
  have hinj : Function.Injective (Matrix.mulVecLin A) := by
    rw [injective_iff_map_eq_zero]
    intro v hv
    by_contra hne
    have hpos := hA.2 v hne
    have hAv : A *ᵥ v = 0 := hv
    rw [hAv, dotProduct_zero] at hpos
    exact lt_irrefl 0 hpos
  have hbij : Function.Bijective (Matrix.mulVecLin A) :=
    ⟨hinj, LinearMap.injective_iff_surjective.mp hinj⟩
  let e : (Fin p → ℝ) ≃ₗ[ℝ] (Fin p → ℝ) := LinearEquiv.ofBijective (Matrix.mulVecLin A) hbij
  let B : Matrix (Fin p) (Fin p) ℝ := LinearMap.toMatrix' e.symm.toLinearMap
  have hBA : B * A = 1 := by
    apply Matrix.toLin'.injective
    apply LinearMap.ext
    intro v
    have h1 : Matrix.toLin' (B * A) v = Matrix.toLin' B (Matrix.toLin' A v) := by
      rw [Matrix.toLin'_mul, LinearMap.comp_apply]
    rw [h1, Matrix.toLin'_toMatrix', Matrix.toLin'_one, LinearMap.id_apply]
    exact e.symm_apply_apply v
  have hdet : B.det * A.det = 1 := by
    rw [← Matrix.det_mul, hBA, Matrix.det_one]
  exact isUnit_iff_ne_zero.mpr (right_ne_zero_of_mul_eq_one hdet)

lemma IsPosDef.isUnit {p : ℕ} {A : Matrix (Fin p) (Fin p) ℝ} (hA : IsPosDef A) : IsUnit A :=
  (Matrix.isUnit_iff_isUnit_det A).mpr hA.isUnit_det

/-- Standard Euclidean norm squared `‖v‖₂^2 = v ⬝ᵥ v` on `Fin p → ℝ`. -/
private def vecSq {p : ℕ} (v : Fin p → ℝ) : ℝ := dotProduct v v

private lemma vecSq_nonneg {p : ℕ} (v : Fin p → ℝ) : 0 ≤ vecSq v := by
  unfold vecSq dotProduct
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)

private lemma vecSq_eq_zero_iff {p : ℕ} {v : Fin p → ℝ} : vecSq v = 0 ↔ v = 0 := by
  unfold vecSq dotProduct
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun i _ => mul_self_nonneg (v i))]
  constructor
  · intro h; ext i
    exact mul_self_eq_zero.mp (h i (Finset.mem_univ i))
  · rintro rfl i _; simp

private lemma vecSq_pos_of_ne_zero {p : ℕ} {v : Fin p → ℝ} (hv : v ≠ 0) : 0 < vecSq v :=
  lt_of_le_of_ne (vecSq_nonneg v) (Ne.symm (mt vecSq_eq_zero_iff.mp hv))

private lemma dotProduct_sq_le_vecSq_mul {p : ℕ} (u v : Fin p → ℝ) :
    (dotProduct u v) ^ 2 ≤ vecSq u * vecSq v := by
  by_cases hv : vecSq v = 0
  · have hv0 : v = 0 := vecSq_eq_zero_iff.mp hv
    simp [hv0, vecSq]
  · have hv_pos : 0 < vecSq v := lt_of_le_of_ne (vecSq_nonneg v) (Ne.symm hv)
    set t : ℝ := dotProduct u v / vecSq v
    have hq : 0 ≤ vecSq (u - t • v) := vecSq_nonneg _
    have hexp : vecSq (u - t • v) = vecSq u - (dotProduct u v) ^ 2 / vecSq v := by
      have hvv : dotProduct v v = vecSq v := rfl
      have huu : dotProduct u u = vecSq u := rfl
      unfold vecSq
      rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, dotProduct_smul,
        smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, smul_eq_mul, smul_eq_mul,
        dotProduct_comm v u, hvv, huu]
      dsimp only [t]
      field_simp [hv]
      ring
    rw [hexp, sub_nonneg, div_le_iff₀ hv_pos] at hq
    exact hq

private noncomputable def vecNorm {p : ℕ} (v : Fin p → ℝ) : ℝ := Real.sqrt (vecSq v)

private lemma vecNorm_nonneg {p : ℕ} (v : Fin p → ℝ) : 0 ≤ vecNorm v := Real.sqrt_nonneg _

private lemma vecNorm_sq {p : ℕ} (v : Fin p → ℝ) : (vecNorm v) ^ 2 = vecSq v :=
  Real.sq_sqrt (vecSq_nonneg v)

private lemma abs_dotProduct_le_vecNorm_mul {p : ℕ} (u v : Fin p → ℝ) :
    |dotProduct u v| ≤ vecNorm u * vecNorm v := by
  have h1 : |dotProduct u v| ^ 2 ≤ (vecNorm u * vecNorm v) ^ 2 := by
    rw [sq_abs, mul_pow, vecNorm_sq, vecNorm_sq]
    exact dotProduct_sq_le_vecSq_mul u v
  nlinarith [abs_nonneg (dotProduct u v), vecNorm_nonneg u, vecNorm_nonneg v,
    mul_nonneg (vecNorm_nonneg u) (vecNorm_nonneg v)]

private lemma vecNorm_add_le {p : ℕ} (u v : Fin p → ℝ) :
    vecNorm (u + v) ≤ vecNorm u + vecNorm v := by
  have hsq : vecSq (u + v) ≤ (vecNorm u + vecNorm v) ^ 2 := by
    have h1 : vecSq (u + v) = vecSq u + 2 * dotProduct u v + vecSq v := by
      unfold vecSq
      rw [add_dotProduct, dotProduct_add, dotProduct_add, dotProduct_comm v u]
      ring
    have h2 : dotProduct u v ≤ vecNorm u * vecNorm v :=
      le_trans (le_abs_self _) (abs_dotProduct_le_vecNorm_mul u v)
    rw [h1, add_sq, vecNorm_sq, vecNorm_sq]
    linarith
  have hnonneg : 0 ≤ vecNorm u + vecNorm v := add_nonneg (vecNorm_nonneg u) (vecNorm_nonneg v)
  rw [vecNorm, ← Real.sqrt_sq hnonneg]
  exact Real.sqrt_le_sqrt hsq

private lemma vecNorm_smul {p : ℕ} (c : ℝ) (v : Fin p → ℝ) :
    vecNorm (c • v) = |c| * vecNorm v := by
  unfold vecNorm vecSq
  rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq,
    Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

private lemma abs_apply_le_vecNorm {p : ℕ} (v : Fin p → ℝ) (i : Fin p) :
    |v i| ≤ vecNorm v := by
  have h1 : (v i) ^ 2 ≤ vecSq v := by
    unfold vecSq dotProduct
    have := Finset.single_le_sum (f := fun j : Fin p => v j * v j)
      (fun j _ => mul_self_nonneg (v j)) (Finset.mem_univ i)
    simpa [sq] using this
  rw [← Real.sqrt_sq_eq_abs, vecNorm]
  exact Real.sqrt_le_sqrt h1

private lemma vecNorm_single {p : ℕ} (j : Fin p) : vecNorm (Pi.single j (1 : ℝ)) = 1 := by
  unfold vecNorm vecSq dotProduct
  rw [Finset.sum_eq_single j]
  · simp
  · intro i _ hij; simp [Pi.single_eq_of_ne hij]
  · intro hj; exact (hj (Finset.mem_univ j)).elim

private lemma abs_matrix_entry_le_opNorm {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) {r : ℝ}
    (hA : ∀ v, vecNorm (A *ᵥ v) ≤ r * vecNorm v) (i j : Fin p) :
    |A i j| ≤ r := by
  have hcol : (A *ᵥ Pi.single j (1 : ℝ)) i = A i j := by
    simp
  calc |A i j| = |(A *ᵥ Pi.single j (1 : ℝ)) i| := by rw [hcol]
    _ ≤ vecNorm (A *ᵥ Pi.single j (1 : ℝ)) := abs_apply_le_vecNorm _ i
    _ ≤ r * vecNorm (Pi.single j (1 : ℝ)) := hA _
    _ = r := by rw [vecNorm_single, mul_one]

/-- PSD Cauchy-Schwarz inequality: `(u ⬝ᵥ A *ᵥ w)^2 ≤ (u ⬝ᵥ A *ᵥ u) * (w ⬝ᵥ A *ᵥ w)`. -/
private lemma posSemidef_cauchy_schwarz {p : ℕ} {A : Matrix (Fin p) (Fin p) ℝ}
    (hA : IsPosSemidef A) (u w : Fin p → ℝ) :
    (dotProduct u (A *ᵥ w)) ^ 2 ≤ dotProduct u (A *ᵥ u) * dotProduct w (A *ᵥ w) := by
  have hsym : ∀ x y : Fin p → ℝ, dotProduct x (A *ᵥ y) = dotProduct y (A *ᵥ x) := fun x y => by
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hA.1, dotProduct_comm]
  by_cases hw : dotProduct w (A *ᵥ w) = 0
  · have hzero : dotProduct u (A *ᵥ w) = 0 := by
      by_contra hne
      set t : ℝ := -(dotProduct u (A *ᵥ u) + 1) / (2 * dotProduct u (A *ᵥ w))
      have hq := hA.2 (u + t • w)
      have hexp : dotProduct (u + t • w) (A *ᵥ (u + t • w)) =
          dotProduct u (A *ᵥ u) + 2 * t * dotProduct u (A *ᵥ w) + t ^ 2 * dotProduct w (A *ᵥ w) := by
        rw [Matrix.mulVec_add, Matrix.mulVec_smul, add_dotProduct, dotProduct_add, dotProduct_add,
          smul_dotProduct, dotProduct_smul, smul_dotProduct, dotProduct_smul,
          smul_eq_mul, smul_eq_mul, smul_eq_mul, smul_eq_mul, hsym w u]
        ring
      rw [hexp, hw, mul_zero, add_zero] at hq
      have hcalc : 2 * t * dotProduct u (A *ᵥ w) = -(dotProduct u (A *ᵥ u) + 1) := by
        dsimp only [t]
        field_simp [hne]
      linarith
    simp [hw, hzero]
  · have hw_pos : 0 < dotProduct w (A *ᵥ w) := lt_of_le_of_ne (hA.2 w) (Ne.symm hw)
    set t : ℝ := dotProduct u (A *ᵥ w) / dotProduct w (A *ᵥ w)
    have hq := hA.2 (u - t • w)
    have hexp : dotProduct (u - t • w) (A *ᵥ (u - t • w)) =
        dotProduct u (A *ᵥ u) - (dotProduct u (A *ᵥ w)) ^ 2 / dotProduct w (A *ᵥ w) := by
      rw [Matrix.mulVec_sub, Matrix.mulVec_smul, sub_dotProduct, dotProduct_sub, dotProduct_sub,
        smul_dotProduct, dotProduct_smul, smul_dotProduct, dotProduct_smul,
        smul_eq_mul, smul_eq_mul, smul_eq_mul, smul_eq_mul, hsym w u]
      dsimp only [t]
      field_simp [hw]
      ring
    rw [hexp, sub_nonneg, div_le_iff₀ hw_pos] at hq
    exact hq

/-- If `0 ⪯ A ⪯ r I` with `r ≥ 0`, then `‖A v‖₂ ≤ r ‖v‖₂` for all `v`. -/
private lemma opNorm_le_of_posSemidef_le {p : ℕ} {A : Matrix (Fin p) (Fin p) ℝ} {r : ℝ}
    (hr : 0 ≤ r) (hA : IsPosSemidef A) (hAr : IsPosSemidef (r • (1 : Matrix (Fin p) (Fin p) ℝ) - A)) :
    ∀ v : Fin p → ℝ, vecNorm (A *ᵥ v) ≤ r * vecNorm v := by
  intro v
  have hle : ∀ x : Fin p → ℝ, dotProduct x (A *ᵥ x) ≤ r * vecSq x := fun x => by
    have h := hAr.2 x
    simp only [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec,
      dotProduct_sub, dotProduct_smul, smul_eq_mul, sub_nonneg] at h
    exact h
  have hcs := posSemidef_cauchy_schwarz hA (A *ᵥ v) v
  have h1 : dotProduct (A *ᵥ v) (A *ᵥ (A *ᵥ v)) ≤ r * vecSq (A *ᵥ v) := hle (A *ᵥ v)
  have h2 : dotProduct v (A *ᵥ v) ≤ r * vecSq v := hle v
  have h3 : 0 ≤ dotProduct v (A *ᵥ v) := hA.2 v
  have h4 : (vecSq (A *ᵥ v)) ^ 2 ≤ (r * vecSq (A *ᵥ v)) * (r * vecSq v) := by
    calc (vecSq (A *ᵥ v)) ^ 2
        = (dotProduct (A *ᵥ v) (A *ᵥ v)) ^ 2 := rfl
      _ ≤ dotProduct (A *ᵥ v) (A *ᵥ (A *ᵥ v)) * dotProduct v (A *ᵥ v) := hcs
      _ ≤ (r * vecSq (A *ᵥ v)) * (r * vecSq v) :=
          mul_le_mul h1 h2 h3 (mul_nonneg hr (vecSq_nonneg _))
  have hsq : vecSq (A *ᵥ v) ≤ (r * vecNorm v) ^ 2 := by
    rw [mul_pow, vecNorm_sq]
    by_cases h0 : vecSq (A *ᵥ v) = 0
    · rw [h0]; exact mul_nonneg (sq_nonneg r) (vecSq_nonneg v)
    · have hpos : 0 < vecSq (A *ᵥ v) := lt_of_le_of_ne (vecSq_nonneg _) (Ne.symm h0)
      nlinarith
  have hnonneg : 0 ≤ r * vecNorm v := mul_nonneg hr (vecNorm_nonneg v)
  rw [vecNorm, ← Real.sqrt_sq hnonneg]
  exact Real.sqrt_le_sqrt hsq

/-- Global uniqueness of the positive-definite matrix square root (purely algebraic trace proof:
`tr((B₁ - B₂) (B₂ (B₁ - B₂) + (B₁ - B₂) B₁)) = 0`). -/
theorem posDef_sqrt_unique_aux {p : ℕ} {Sig B₁ B₂ : Matrix (Fin p) (Fin p) ℝ}
    (hB₁ : IsPosDef B₁) (hB₂ : IsPosDef B₂) (h1 : B₁ * B₁ = Sig) (h2 : B₂ * B₂ = Sig) :
    B₁ = B₂ := by
  set X : Matrix (Fin p) (Fin p) ℝ := B₁ - B₂
  have hX_symm : Xᵀ = X := by
    simp [X, Matrix.transpose_sub, hB₁.1, hB₂.1]
  have hsylv : B₂ * X + X * B₁ = 0 := by
    dsimp only [X]
    rw [Matrix.mul_sub, Matrix.sub_mul, h1, h2]
    abel
  have htr0 : (X * (B₂ * X) + X * (X * B₁)).trace = 0 := by
    rw [← Matrix.mul_add, hsylv, Matrix.mul_zero, Matrix.trace_zero]
  have htr1 : (X * (X * B₁)).trace = (Xᵀ * B₁ * X).trace := by
    rw [← Matrix.mul_assoc, Matrix.trace_mul_comm (X * X) B₁, ← Matrix.mul_assoc, hX_symm,
      Matrix.trace_mul_comm (B₁ * X) X, Matrix.mul_assoc]
  have htr2 : (X * (B₂ * X)).trace = (Xᵀ * B₂ * X).trace := by
    rw [hX_symm, Matrix.mul_assoc]
  rw [Matrix.trace_add, htr1, htr2] at htr0
  have hcol_trace : ∀ (B : Matrix (Fin p) (Fin p) ℝ),
      (Xᵀ * B * X).trace = ∑ j : Fin p, dotProduct (X *ᵥ Pi.single j (1 : ℝ)) (B *ᵥ (X *ᵥ Pi.single j (1 : ℝ))) := by
    intro B
    have hcol : ∀ (j : Fin p), X *ᵥ Pi.single j (1 : ℝ) = fun k => X k j := fun j =>
      funext fun k => by simp
    simp_rw [hcol]
    simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply,
      dotProduct, Matrix.mulVec]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp_rw [Finset.mul_sum, Finset.sum_mul, mul_assoc]
    rw [Finset.sum_comm]
  rw [hcol_trace B₂, hcol_trace B₁] at htr0
  have hnonneg1 : 0 ≤ ∑ j : Fin p, dotProduct (X *ᵥ Pi.single j (1 : ℝ)) (B₁ *ᵥ (X *ᵥ Pi.single j (1 : ℝ))) :=
    Finset.sum_nonneg fun j _ => hB₁.isPosSemidef.2 _
  have hnonneg2 : 0 ≤ ∑ j : Fin p, dotProduct (X *ᵥ Pi.single j (1 : ℝ)) (B₂ *ᵥ (X *ᵥ Pi.single j (1 : ℝ))) :=
    Finset.sum_nonneg fun j _ => hB₂.isPosSemidef.2 _
  have hsum1 : ∑ j : Fin p, dotProduct (X *ᵥ Pi.single j (1 : ℝ)) (B₁ *ᵥ (X *ᵥ Pi.single j (1 : ℝ))) = 0 := by
    linarith
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun j _ => hB₁.isPosSemidef.2 _)] at hsum1
  have hX0 : X = 0 := by
    ext i j
    have hj : X *ᵥ Pi.single j (1 : ℝ) = 0 := by
      by_contra hne
      have hpos : 0 < dotProduct (X *ᵥ Pi.single j (1 : ℝ)) (B₁ *ᵥ (X *ᵥ Pi.single j (1 : ℝ))) :=
        hB₁.2 _ hne
      linarith [hsum1 j (Finset.mem_univ j)]
    have := congrFun hj i
    simpa [Matrix.mulVec_single_one] using this
  exact sub_eq_zero.mp hX0

/-- Continuity of matrix multiplication, transpose, determinant, and adjugate on `Matrix (Fin p) (Fin p) ℝ`. -/
private lemma continuous_matrix_mul {p : ℕ} :
    Continuous (fun P : Matrix (Fin p) (Fin p) ℝ × Matrix (Fin p) (Fin p) ℝ => P.1 * P.2) := by
  refine continuous_pi fun i => continuous_pi fun j => ?_
  simp only [Matrix.mul_apply]
  refine continuous_finset_sum _ fun k _ => ?_
  exact (((continuous_apply k).comp ((continuous_apply i).comp continuous_fst)).mul
    ((continuous_apply j).comp ((continuous_apply k).comp continuous_snd)))

private lemma continuous_matrix_transpose {p : ℕ} :
    Continuous (fun A : Matrix (Fin p) (Fin p) ℝ => Aᵀ) :=
  continuous_pi fun i => continuous_pi fun j => (continuous_apply i).comp (continuous_apply j)

private lemma continuous_matrix_det {p : ℕ} :
    Continuous (fun A : Matrix (Fin p) (Fin p) ℝ => A.det) := by
  simp only [Matrix.det_apply]
  refine continuous_finset_sum _ fun σ _ => ?_
  refine Continuous.smul continuous_const (continuous_finset_prod _ fun i _ => ?_)
  exact (continuous_apply i).comp (continuous_apply (σ i))

private lemma continuous_matrix_adjugate {p : ℕ} :
    Continuous (fun A : Matrix (Fin p) (Fin p) ℝ => A.adjugate) := by
  refine continuous_pi fun i => continuous_pi fun j => ?_
  simp only [Matrix.adjugate_apply, Matrix.det_apply]
  refine continuous_finset_sum _ fun σ _ => ?_
  refine Continuous.smul continuous_const (continuous_finset_prod _ fun k _ => ?_)
  by_cases hkj : σ k = j
  · simp [Matrix.updateRow_apply, hkj]
    exact continuous_const
  · simp only [Matrix.updateRow_apply, hkj, ↓reduceIte]
    exact (continuous_apply k).comp (continuous_apply (σ k))

/-- Existence of a symmetric positive-definite matrix square root via contractive iteration
`Y₀ = 0`, `Y_{k+1} = (1/2) • (E + Y_k^2)` for `E = I - t⁻¹ Sig`. -/
private lemma exists_posDef_sqrt {p : ℕ} {Sig : Matrix (Fin p) (Fin p) ℝ} (hSig : IsPosDef Sig) :
    ∃ B : Matrix (Fin p) (Fin p) ℝ, IsPosDef B ∧ B * B = Sig := by
  by_cases hp : p = 0
  · subst hp
    refine ⟨0, ?_, by ext i; exact Fin.elim0 i⟩
    refine ⟨by ext i; exact Fin.elim0 i, fun x hx => ?_⟩
    exact (hx (by ext i; exact Fin.elim0 i)).elim
  haveI : Nonempty (Fin p) := ⟨⟨0, Nat.pos_of_ne_zero hp⟩⟩
  -- Step 1: Upper bound `vᵀ Sig v ≤ t ‖v‖₂^2` with `t = 1 + frobSq Sig > 0`.
  set t : ℝ := 1 + frobSq Sig
  have ht_pos : 0 < t := by linarith [frobSq_nonneg Sig]
  have hupper : ∀ v : Fin p → ℝ, dotProduct v (Sig *ᵥ v) ≤ t * vecSq v := by
    intro v
    have hcs1 : (dotProduct v (Sig *ᵥ v)) ^ 2 ≤ vecSq v * vecSq (Sig *ᵥ v) :=
      dotProduct_sq_le_vecSq_mul v (Sig *ᵥ v)
    have hrow : vecSq (Sig *ᵥ v) ≤ frobSq Sig * vecSq v := by
      unfold vecSq dotProduct frobSq
      simp only [Matrix.mulVec, dotProduct]
      calc ∑ i : Fin p, (∑ j : Fin p, Sig i j * v j) * (∑ j : Fin p, Sig i j * v j)
          = ∑ i : Fin p, (dotProduct (Sig i) v) ^ 2 := by
              refine Finset.sum_congr rfl fun i _ => by simp [dotProduct, sq]
        _ ≤ ∑ i : Fin p, vecSq (Sig i) * vecSq v :=
              Finset.sum_le_sum fun i _ => dotProduct_sq_le_vecSq_mul (Sig i) v
        _ = (∑ i : Fin p, ∑ j : Fin p, (Sig i j) ^ 2) * vecSq v := by
              rw [← Finset.sum_mul]
              congr 1
              refine Finset.sum_congr rfl fun i _ => by simp [vecSq, dotProduct, sq]
    have hsq : (dotProduct v (Sig *ᵥ v)) ^ 2 ≤ frobSq Sig * (vecSq v) ^ 2 := by
      calc (dotProduct v (Sig *ᵥ v)) ^ 2
          ≤ vecSq v * vecSq (Sig *ᵥ v) := hcs1
        _ ≤ vecSq v * (frobSq Sig * vecSq v) := mul_le_mul_of_nonneg_left hrow (vecSq_nonneg v)
        _ = frobSq Sig * (vecSq v) ^ 2 := by ring
    have hnonneg_frob : 0 ≤ frobSq Sig := frobSq_nonneg Sig
    have hnonneg_v : 0 ≤ vecSq v := vecSq_nonneg v
    have hle_t : frobSq Sig ≤ t ^ 2 := by nlinarith
    nlinarith [sq_nonneg (t * vecSq v - dotProduct v (Sig *ᵥ v)),
      mul_nonneg ht_pos.le hnonneg_v]
  -- Step 2: Uniform positive lower bound `η ‖v‖₂^2 ≤ vᵀ Sig v` via compactness of the Euclidean unit sphere.
  let S : Set (Fin p → ℝ) := {v | vecSq v = 1}
  have hS_closed : IsClosed S := by
    have hcont : Continuous (vecSq (p := p)) := by
      unfold vecSq dotProduct
      exact continuous_finset_sum _ fun i _ => (continuous_apply i).mul (continuous_apply i)
    exact isClosed_eq hcont continuous_const
  have hS_sub : S ⊆ Set.pi Set.univ (fun _ : Fin p => Set.Icc (-1 : ℝ) 1) := by
    intro v hv i _
    have h1 : |v i| ≤ 1 := by
      calc |v i| ≤ vecNorm v := abs_apply_le_vecNorm v i
        _ = Real.sqrt 1 := by rw [vecNorm, hv]
        _ = 1 := Real.sqrt_one
    exact abs_le.mp h1
  have hS_compact : IsCompact S :=
    (isCompact_univ_pi fun _ => isCompact_Icc).of_isClosed_subset hS_closed hS_sub
  have hS_nonempty : S.Nonempty := by
    refine ⟨Pi.single ⟨0, Nat.pos_of_ne_zero hp⟩ (1 : ℝ), ?_⟩
    show vecSq (Pi.single ⟨0, Nat.pos_of_ne_zero hp⟩ (1 : ℝ)) = 1
    rw [← vecNorm_sq, vecNorm_single, one_pow]
  have hquad_cont : Continuous (fun v : Fin p → ℝ => dotProduct v (Sig *ᵥ v)) := by
    simp only [dotProduct, Matrix.mulVec]
    refine continuous_finset_sum _ fun i _ =>
      (continuous_apply i).mul (continuous_finset_sum _ fun j _ =>
        continuous_const.mul (continuous_apply j))
  obtain ⟨v₀, hv₀S, hv₀_min⟩ := hS_compact.exists_isMinOn hS_nonempty hquad_cont.continuousOn
  set η : ℝ := dotProduct v₀ (Sig *ᵥ v₀)
  have hv₀_ne : v₀ ≠ 0 := by
    intro h0; have : vecSq v₀ = 1 := hv₀S; rw [h0] at this; simp [vecSq] at this
  have hη_pos : 0 < η := hSig.2 v₀ hv₀_ne
  have hlower : ∀ v : Fin p → ℝ, η * vecSq v ≤ dotProduct v (Sig *ᵥ v) := by
    intro v
    by_cases hv : v = 0
    · simp [hv, vecSq]
    · set c : ℝ := (vecNorm v)⁻¹
      have hvn : 0 < vecNorm v := Real.sqrt_pos.mpr (vecSq_pos_of_ne_zero hv)
      have hcv : c • v ∈ S := by
        show vecSq (c • v) = 1
        rw [← vecNorm_sq, vecNorm_smul, abs_of_pos (inv_pos.mpr hvn), inv_mul_cancel₀ hvn.ne',
          one_pow]
      have hmin : η ≤ dotProduct (c • v) (Sig *ᵥ (c • v)) := hv₀_min hcv
      have hscale : dotProduct (c • v) (Sig *ᵥ (c • v)) = c ^ 2 * dotProduct v (Sig *ᵥ v) := by
        rw [Matrix.mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
        ring
      rw [hscale] at hmin
      have hc2 : c ^ 2 = (vecSq v)⁻¹ := by
        dsimp only [c]; rw [inv_pow, vecNorm_sq]
      rw [hc2] at hmin
      have hvp : 0 < vecSq v := vecSq_pos_of_ne_zero hv
      calc η * vecSq v
          ≤ (vecSq v)⁻¹ * dotProduct v (Sig *ᵥ v) * vecSq v :=
            mul_le_mul_of_nonneg_right hmin hvp.le
        _ = dotProduct v (Sig *ᵥ v) := by field_simp [hvp.ne']
  have hη_le_t : η ≤ t := by
    have := hupper v₀
    have h1 : vecSq v₀ = 1 := hv₀S
    rw [h1, mul_one] at this
    exact this
  -- Step 3: Set `E = 1 - t⁻¹ • Sig`, verify `0 ⪯ E ⪯ r • 1` with `r = 1 - η / t ∈ [0, 1)`.
  set E : Matrix (Fin p) (Fin p) ℝ := 1 - t⁻¹ • Sig
  set r : ℝ := 1 - η / t
  have hr_nonneg : 0 ≤ r := by
    dsimp only [r]
    have : η / t ≤ 1 := (div_le_one ht_pos).mpr hη_le_t
    linarith
  have hr_lt_one : r < 1 := by
    dsimp only [r]
    have : 0 < η / t := div_pos hη_pos ht_pos
    linarith
  have hE_symm : Eᵀ = E := by
    simp [E, Matrix.transpose_sub, Matrix.transpose_smul, hSig.1]
  have hE_psd : IsPosSemidef E := by
    refine ⟨hE_symm, fun v => ?_⟩
    simp only [E, Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec,
      dotProduct_sub, dotProduct_smul, smul_eq_mul, sub_nonneg]
    have hv := hupper v
    calc t⁻¹ * dotProduct v (Sig *ᵥ v)
        ≤ t⁻¹ * (t * vecSq v) := mul_le_mul_of_nonneg_left hv (inv_nonneg.mpr ht_pos.le)
      _ = vecSq v := by field_simp [ht_pos.ne']
  have hEr_psd : IsPosSemidef (r • (1 : Matrix (Fin p) (Fin p) ℝ) - E) := by
    refine ⟨by simp [Matrix.transpose_sub, Matrix.transpose_smul, hE_symm], fun v => ?_⟩
    simp only [E, Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec,
      dotProduct_sub, dotProduct_smul, smul_eq_mul]
    have hl := hlower v
    have hcalc : r * vecSq v - (vecSq v - t⁻¹ * dotProduct v (Sig *ᵥ v)) =
        t⁻¹ * (dotProduct v (Sig *ᵥ v) - η * vecSq v) := by
      dsimp only [r]
      field_simp [ht_pos.ne']
      ring
    show 0 ≤ r * vecSq v - (vecSq v - t⁻¹ * dotProduct v (Sig *ᵥ v))
    rw [hcalc]
    exact mul_nonneg (inv_nonneg.mpr ht_pos.le) (sub_nonneg.mpr hl)
  have hE_op : ∀ v : Fin p → ℝ, vecNorm (E *ᵥ v) ≤ r * vecNorm v :=
    opNorm_le_of_posSemidef_le hr_nonneg hE_psd hEr_psd
  -- Step 4: Contractive iteration `Y 0 = 0`, `Y (k + 1) = (1/2) • (E + Y k * Y k)`.
  let Y : ℕ → Matrix (Fin p) (Fin p) ℝ :=
    Nat.rec 0 (fun _ Yk => ((2 : ℝ)⁻¹) • (E + Yk * Yk))
  set ρ : ℝ := 1 - Real.sqrt (1 - r)
  have h1mr_pos : 0 < 1 - r := by linarith
  have hρ_nonneg : 0 ≤ ρ := by
    dsimp only [ρ]
    have hsq : Real.sqrt (1 - r) ≤ Real.sqrt 1 := Real.sqrt_le_sqrt (by linarith)
    rw [Real.sqrt_one] at hsq
    linarith
  have hρ_lt_one : ρ < 1 := by
    dsimp only [ρ]
    linarith [Real.sqrt_pos.mpr h1mr_pos]
  have hρ_eq : (2 : ℝ)⁻¹ * (r + ρ ^ 2) = ρ := by
    have hsq : (Real.sqrt (1 - r)) ^ 2 = 1 - r := Real.sq_sqrt h1mr_pos.le
    dsimp only [ρ]
    nlinarith
  have hY_symm : ∀ k, (Y k)ᵀ = Y k := by
    intro k
    induction k with
    | zero => simp [Y]
    | succ k ih =>
      show (((2 : ℝ)⁻¹) • (E + Y k * Y k))ᵀ = ((2 : ℝ)⁻¹) • (E + Y k * Y k)
      rw [Matrix.transpose_smul, Matrix.transpose_add, Matrix.transpose_mul, hE_symm, ih]
  have hY_op : ∀ k v, vecNorm (Y k *ᵥ v) ≤ ρ * vecNorm v := by
    intro k
    induction k with
    | zero =>
      intro v
      simp [Y, vecNorm, vecSq]
      exact mul_nonneg hρ_nonneg (vecNorm_nonneg v)
    | succ k ih =>
      intro v
      show vecNorm ((((2 : ℝ)⁻¹) • (E + Y k * Y k)) *ᵥ v) ≤ ρ * vecNorm v
      rw [Matrix.smul_mulVec, vecNorm_smul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ (2 : ℝ)⁻¹),
        Matrix.add_mulVec, ← Matrix.mulVec_mulVec]
      calc (2 : ℝ)⁻¹ * vecNorm (E *ᵥ v + Y k *ᵥ (Y k *ᵥ v))
          ≤ (2 : ℝ)⁻¹ * (vecNorm (E *ᵥ v) + vecNorm (Y k *ᵥ (Y k *ᵥ v))) :=
            mul_le_mul_of_nonneg_left (vecNorm_add_le _ _) (by positivity)
        _ ≤ (2 : ℝ)⁻¹ * (r * vecNorm v + ρ * (ρ * vecNorm v)) := by
            refine mul_le_mul_of_nonneg_left (add_le_add (hE_op v) ?_) (by positivity)
            exact le_trans (ih (Y k *ᵥ v)) (mul_le_mul_of_nonneg_left (ih v) hρ_nonneg)
        _ = (2 : ℝ)⁻¹ * (r + ρ ^ 2) * vecNorm v := by ring
        _ = ρ * vecNorm v := by rw [hρ_eq]
  have hY_diff_op : ∀ k v, vecNorm ((Y (k + 1) - Y k) *ᵥ v) ≤ (r / 2) * ρ ^ k * vecNorm v := by
    intro k
    induction k with
    | zero =>
      intro v
      have h0 : Y (0 + 1) - Y 0 = ((2 : ℝ)⁻¹) • E := by simp [Y]
      rw [h0, Matrix.smul_mulVec, vecNorm_smul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ (2 : ℝ)⁻¹)]
      have := hE_op v
      simp only [pow_zero, mul_one]
      linarith
    | succ k ih =>
      intro v
      have hstep : Y (k + 2) - Y (k + 1) =
          ((2 : ℝ)⁻¹) • (Y (k + 1) * (Y (k + 1) - Y k) + (Y (k + 1) - Y k) * Y k) := by
        show ((2 : ℝ)⁻¹) • (E + Y (k + 1) * Y (k + 1)) - ((2 : ℝ)⁻¹) • (E + Y k * Y k) = _
        rw [← smul_sub, Matrix.mul_sub, Matrix.sub_mul]
        congr 1
        abel
      rw [hstep, Matrix.smul_mulVec, vecNorm_smul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ (2 : ℝ)⁻¹),
        Matrix.add_mulVec, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]
      have h1 : vecNorm (Y (k + 1) *ᵥ ((Y (k + 1) - Y k) *ᵥ v)) ≤
          ρ * ((r / 2) * ρ ^ k * vecNorm v) :=
        le_trans (hY_op (k + 1) _) (mul_le_mul_of_nonneg_left (ih v) hρ_nonneg)
      have h2 : vecNorm ((Y (k + 1) - Y k) *ᵥ (Y k *ᵥ v)) ≤
          (r / 2) * ρ ^ k * (ρ * vecNorm v) :=
        le_trans (ih (Y k *ᵥ v))
          (mul_le_mul_of_nonneg_left (hY_op k v) (by positivity))
      calc (2 : ℝ)⁻¹ * vecNorm (Y (k + 1) *ᵥ ((Y (k + 1) - Y k) *ᵥ v) +
              (Y (k + 1) - Y k) *ᵥ (Y k *ᵥ v))
          ≤ (2 : ℝ)⁻¹ * (vecNorm (Y (k + 1) *ᵥ ((Y (k + 1) - Y k) *ᵥ v)) +
              vecNorm ((Y (k + 1) - Y k) *ᵥ (Y k *ᵥ v))) :=
            mul_le_mul_of_nonneg_left (vecNorm_add_le _ _) (by positivity)
        _ ≤ (2 : ℝ)⁻¹ * (ρ * ((r / 2) * ρ ^ k * vecNorm v) +
              (r / 2) * ρ ^ k * (ρ * vecNorm v)) :=
            mul_le_mul_of_nonneg_left (add_le_add h1 h2) (by positivity)
        _ = (r / 2) * ρ ^ (k + 1) * vecNorm v := by rw [pow_succ]; ring
  -- Step 5: Entrywise Cauchy convergence of `Y k` to a matrix `Yinf`.
  have hY_cauchy : ∀ i j : Fin p, CauchySeq (fun k => Y k i j) := by
    intro i j
    refine cauchySeq_of_le_geometric ρ (r / 2) hρ_lt_one fun k => ?_
    rw [Real.dist_eq, abs_sub_comm]
    simpa [Matrix.sub_apply] using abs_matrix_entry_le_opNorm (Y (k + 1) - Y k) (hY_diff_op k) i j
  have hY_conv : ∀ i j : Fin p, ∃ y : ℝ, Tendsto (fun k => Y k i j) atTop (nhds y) :=
    fun i j => cauchySeq_tendsto_of_complete (hY_cauchy i j)
  choose Ylim hYlim_entry using hY_conv
  let Yinf : Matrix (Fin p) (Fin p) ℝ := Matrix.of Ylim
  have hYlim : Tendsto Y atTop (nhds Yinf) :=
    tendsto_pi_nhds.mpr fun i => tendsto_pi_nhds.mpr fun j => hYlim_entry i j
  -- Step 6: Pass symmetry, operator norm bound, and fixed-point equation to the limit.
  have hYinf_symm : Yinfᵀ = Yinf := by
    have h1 : Tendsto (fun k => (Y k)ᵀ) atTop (nhds Yinfᵀ) :=
      continuous_matrix_transpose.continuousAt.tendsto.comp hYlim
    have h2 : Tendsto (fun k => (Y k)ᵀ) atTop (nhds Yinf) := by
      simpa only [hY_symm] using hYlim
    exact tendsto_nhds_unique h1 h2
  have hYinf_eq : Yinf = ((2 : ℝ)⁻¹) • (E + Yinf * Yinf) := by
    have h1 : Tendsto (fun k => Y (k + 1)) atTop (nhds Yinf) :=
      hYlim.comp (tendsto_add_atTop_nat 1)
    have h2 : Tendsto (fun k => ((2 : ℝ)⁻¹) • (E + Y k * Y k)) atTop
        (nhds (((2 : ℝ)⁻¹) • (E + Yinf * Yinf))) := by
      have hmul : Tendsto (fun k => Y k * Y k) atTop (nhds (Yinf * Yinf)) :=
        continuous_matrix_mul.continuousAt.tendsto.comp (hYlim.prodMk_nhds hYlim)
      exact (continuous_const_smul (2 : ℝ)⁻¹).continuousAt.tendsto.comp
        ((continuous_add_left E).continuousAt.tendsto.comp hmul)
    exact tendsto_nhds_unique h1 h2
  have hYinf_op : ∀ v : Fin p → ℝ, vecNorm (Yinf *ᵥ v) ≤ ρ * vecNorm v := by
    intro v
    have hmulv : Tendsto (fun k => Y k *ᵥ v) atTop (nhds (Yinf *ᵥ v)) := by
      refine tendsto_pi_nhds.mpr fun i => ?_
      simp only [Matrix.mulVec, dotProduct]
      exact tendsto_finset_sum _ fun j _ => (hYlim_entry i j).mul_const (v j)
    have hnorm : Tendsto (fun k => vecNorm (Y k *ᵥ v)) atTop (nhds (vecNorm (Yinf *ᵥ v))) := by
      unfold vecNorm vecSq dotProduct
      refine Real.continuous_sqrt.continuousAt.tendsto.comp ?_
      exact tendsto_finset_sum _ fun i _ =>
        ((tendsto_pi_nhds.mp hmulv i).mul (tendsto_pi_nhds.mp hmulv i))
    exact le_of_tendsto hnorm (Eventually.of_forall fun k => hY_op k v)
  -- Step 7: `B = √t • (1 - Yinf)` is symmetric positive definite and satisfies `B * B = Sig`.
  set B : Matrix (Fin p) (Fin p) ℝ := Real.sqrt t • (1 - Yinf)
  have hB_symm : Bᵀ = B := by
    simp [B, Matrix.transpose_smul, Matrix.transpose_sub, hYinf_symm]
  have hB_pd : IsPosDef B := by
    refine ⟨hB_symm, fun v hv => ?_⟩
    simp only [B, Matrix.smul_mulVec, Matrix.sub_mulVec, Matrix.one_mulVec,
      dotProduct_smul, dotProduct_sub, smul_eq_mul]
    have h1 : dotProduct v (Yinf *ᵥ v) ≤ ρ * vecSq v := by
      calc dotProduct v (Yinf *ᵥ v)
          ≤ |dotProduct v (Yinf *ᵥ v)| := le_abs_self _
        _ ≤ vecNorm v * vecNorm (Yinf *ᵥ v) := abs_dotProduct_le_vecNorm_mul v (Yinf *ᵥ v)
        _ ≤ vecNorm v * (ρ * vecNorm v) := mul_le_mul_of_nonneg_left (hYinf_op v) (vecNorm_nonneg v)
        _ = ρ * (vecNorm v) ^ 2 := by ring
        _ = ρ * vecSq v := by rw [vecNorm_sq]
    have hvp : 0 < vecSq v := vecSq_pos_of_ne_zero hv
    have hpos : 0 < vecSq v - dotProduct v (Yinf *ᵥ v) := by nlinarith
    exact mul_pos (Real.sqrt_pos.mpr ht_pos) hpos
  have hBB : B * B = Sig := by
    have hS2 : (1 - Yinf) * (1 - Yinf) = 1 - E := by
      have h2Y : (2 : ℝ) • Yinf = E + Yinf * Yinf := by
        have := congrArg (fun M => (2 : ℝ) • M) hYinf_eq
        simpa [smul_smul] using this
      calc (1 - Yinf) * (1 - Yinf)
          = 1 - Yinf - Yinf + Yinf * Yinf := by
              simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one]
              abel
        _ = 1 - (2 : ℝ) • Yinf + Yinf * Yinf := by
              have htwo : (2 : ℝ) • Yinf = Yinf + Yinf := two_smul ℝ Yinf
              rw [htwo]; abel
        _ = 1 - (E + Yinf * Yinf) + Yinf * Yinf := by rw [h2Y]
        _ = 1 - E := by abel
    calc B * B
        = (Real.sqrt t * Real.sqrt t) • ((1 - Yinf) * (1 - Yinf)) := by
            dsimp only [B]; rw [smul_mul_smul_comm]
      _ = t • (1 - E) := by rw [Real.mul_self_sqrt ht_pos.le, hS2]
      _ = t • (t⁻¹ • Sig) := by simp [E]
      _ = Sig := by rw [smul_smul, mul_inv_cancel₀ ht_pos.ne', one_smul]
  exact ⟨B, hB_pd, hBB⟩

/-- Exact existence and uniqueness of the positive-definite matrix square root. -/
theorem existsUnique_posDef_sqrt {p : ℕ} {Sig : Matrix (Fin p) (Fin p) ℝ} (hSig : IsPosDef Sig) :
    ∃! B : Matrix (Fin p) (Fin p) ℝ, IsPosDef B ∧ B * B = Sig := by
  obtain ⟨B, hB, hBB⟩ := exists_posDef_sqrt hSig
  exact ⟨B, ⟨hB, hBB⟩, fun B' ⟨hB', hB'B'⟩ => posDef_sqrt_unique_aux hB' hB hB'B' hBB⟩

/-- Choice-independent symmetric positive-definite matrix square root `Sig^{1/2}`. -/
noncomputable def posDefSqrt {p : ℕ} (Sig : Matrix (Fin p) (Fin p) ℝ) (hSig : IsPosDef Sig) :
    Matrix (Fin p) (Fin p) ℝ :=
  (existsUnique_posDef_sqrt hSig).choose

lemma posDefSqrt_posDef {p : ℕ} {Sig : Matrix (Fin p) (Fin p) ℝ} (hSig : IsPosDef Sig) :
    IsPosDef (posDefSqrt Sig hSig) :=
  (existsUnique_posDef_sqrt hSig).choose_spec.1.1

lemma posDefSqrt_mul_self {p : ℕ} {Sig : Matrix (Fin p) (Fin p) ℝ} (hSig : IsPosDef Sig) :
    posDefSqrt Sig hSig * posDefSqrt Sig hSig = Sig :=
  (existsUnique_posDef_sqrt hSig).choose_spec.1.2

theorem posDefSqrt_unique {p : ℕ} {Sig B : Matrix (Fin p) (Fin p) ℝ}
    (hSig : IsPosDef Sig) (hB : IsPosDef B) (hBB : B * B = Sig) :
    B = posDefSqrt Sig hSig :=
  (existsUnique_posDef_sqrt hSig).choose_spec.2 B ⟨hB, hBB⟩

lemma posDefSqrt_diagonal {p : ℕ} {d : Fin p → ℝ} (hd : ∀ i, 0 < d i)
    (hD : IsPosDef (Matrix.diagonal d)) :
    posDefSqrt (Matrix.diagonal d) hD = Matrix.diagonal (fun i => Real.sqrt (d i)) := by
  symm
  refine posDefSqrt_unique hD (isPosDef_diagonal fun i => Real.sqrt_pos.mpr (hd i)) ?_
  rw [Matrix.diagonal_mul_diagonal]
  congr 1
  ext i
  exact Real.mul_self_sqrt (hd i).le

lemma posDefSqrt_smul_one {p : ℕ} {s : ℝ} (hs : 0 < s)
    (hS : IsPosDef (s • (1 : Matrix (Fin p) (Fin p) ℝ))) :
    posDefSqrt (s • (1 : Matrix (Fin p) (Fin p) ℝ)) hS =
      Real.sqrt s • (1 : Matrix (Fin p) (Fin p) ℝ) := by
  symm
  refine posDefSqrt_unique hS (isPosDef_smul_one (Real.sqrt_pos.mpr hs)) ?_
  rw [smul_mul_smul_comm, mul_one, Real.mul_self_sqrt hs.le]

/-! #### Exact Moore-Penrose Pseudoinverse: Existence, Uniqueness, Involution, and Tikhonov Limit -/

/-- The four defining Penrose axioms for the Moore-Penrose pseudoinverse of a real square matrix. -/
def IsMoorePenrose {p : ℕ} (A B : Matrix (Fin p) (Fin p) ℝ) : Prop :=
  A * B * A = A ∧ B * A * B = B ∧ (A * B)ᵀ = A * B ∧ (B * A)ᵀ = B * A

/-- Global uniqueness of the Moore-Penrose pseudoinverse. -/
theorem isMoorePenrose_unique {p : ℕ} {A B₁ B₂ : Matrix (Fin p) (Fin p) ℝ}
    (h₁ : IsMoorePenrose A B₁) (h₂ : IsMoorePenrose A B₂) : B₁ = B₂ := by
  rcases h₁ with ⟨h1a, h1b, h1c, h1d⟩
  rcases h₂ with ⟨h2a, h2b, h2c, h2d⟩
  have hleft : B₁ = B₁ * A * B₂ := by
    calc B₁ = B₁ * A * B₁ := h1b.symm
      _ = B₁ * (A * B₁) := by rw [Matrix.mul_assoc]
      _ = B₁ * (A * B₁)ᵀ := by rw [h1c]
      _ = B₁ * B₁ᵀ * Aᵀ := by rw [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = B₁ * B₁ᵀ * (A * B₂ * A)ᵀ := by rw [h2a]
      _ = B₁ * B₁ᵀ * (Aᵀ * (A * B₂)ᵀ) := by rw [Matrix.transpose_mul]
      _ = B₁ * (B₁ᵀ * Aᵀ) * (A * B₂) := by rw [h2c]; simp only [Matrix.mul_assoc]
      _ = B₁ * (A * B₁)ᵀ * (A * B₂) := by rw [Matrix.transpose_mul]
      _ = B₁ * (A * B₁) * (A * B₂) := by rw [h1c]
      _ = (B₁ * A * B₁) * A * B₂ := by simp only [Matrix.mul_assoc]
      _ = B₁ * A * B₂ := by rw [h1b]
  have hright : B₁ * A * B₂ = B₂ := by
    calc B₁ * A * B₂ = (B₁ * A)ᵀ * B₂ := by rw [h1d]
      _ = Aᵀ * B₁ᵀ * B₂ := by rw [Matrix.transpose_mul]
      _ = (A * B₂ * A)ᵀ * B₁ᵀ * B₂ := by rw [h2a]
      _ = (A * (B₂ * A))ᵀ * B₁ᵀ * B₂ := by rw [Matrix.mul_assoc A B₂ A]
      _ = (B₂ * A)ᵀ * Aᵀ * B₁ᵀ * B₂ := by rw [Matrix.transpose_mul]
      _ = B₂ * A * (Aᵀ * B₁ᵀ) * B₂ := by rw [h2d]; simp only [Matrix.mul_assoc]
      _ = B₂ * A * (B₁ * A)ᵀ * B₂ := by rw [Matrix.transpose_mul]
      _ = B₂ * A * (B₁ * A) * B₂ := by rw [h1d]
      _ = B₂ * (A * B₁ * A) * B₂ := by simp only [Matrix.mul_assoc]
      _ = B₂ * A * B₂ := by rw [h1a]
      _ = B₂ := h2b
  exact hleft.trans hright

/-- Orthogonal complement of a subspace `W ⊆ (Fin p → ℝ)` under the standard dot product. -/
private def dotOrtho {p : ℕ} (W : Submodule ℝ (Fin p → ℝ)) : Submodule ℝ (Fin p → ℝ) where
  carrier := {v | ∀ w ∈ W, dotProduct v w = 0}
  add_mem' {u v} hu hv w hw := by rw [add_dotProduct, hu w hw, hv w hw, add_zero]
  zero_mem' w _ := zero_dotProduct w
  smul_mem' c {v} hv w hw := by rw [smul_dotProduct, hv w hw, smul_zero]

private lemma isCompl_dotOrtho {p : ℕ} (W : Submodule ℝ (Fin p → ℝ)) :
    IsCompl W (dotOrtho W) := by
  have hdisj : Disjoint W (dotOrtho W) := by
    rw [Submodule.disjoint_def]
    intro x hxW hxO
    exact vecSq_eq_zero_iff.mp (hxO x hxW)
  -- Use a finite basis `b` of `W` to define `Φ : (Fin p → ℝ) →ₗ[ℝ] (Fin (finrank ℝ W) → ℝ)`.
  let b := Module.finBasis ℝ W
  let Φ : (Fin p → ℝ) →ₗ[ℝ] (Fin (Module.finrank ℝ W) → ℝ) :=
    { toFun := fun v i => dotProduct v (b i).1
      map_add' := fun v₁ v₂ => by ext i; exact add_dotProduct v₁ v₂ (b i).1
      map_smul' := fun c v => by ext i; simp [smul_dotProduct] }
  have hker : LinearMap.ker Φ = dotOrtho W := by
    ext v
    simp only [LinearMap.mem_ker, dotOrtho, Submodule.mem_mk, AddSubmonoid.mem_mk,
      AddSubsemigroup.mem_mk, Set.mem_setOf_eq]
    constructor
    · intro hv w hw
      have hrep : (⟨w, hw⟩ : W) = ∑ i, b.repr ⟨w, hw⟩ i • b i := (b.sum_repr ⟨w, hw⟩).symm
      have hw_eq : w = ∑ i, b.repr ⟨w, hw⟩ i • (b i).1 := by
        simpa only [AddSubmonoidClass.coe_finset_sum, SetLike.val_smul] using
          congrArg Subtype.val hrep
      rw [hw_eq, dotProduct_sum]
      refine Finset.sum_eq_zero fun i _ => ?_
      rw [dotProduct_smul, smul_eq_mul]
      have hvi : dotProduct v (b i).1 = 0 := congrFun hv i
      rw [hvi, mul_zero]
    · intro hv
      ext i
      exact hv (b i).1 (b i).2
  have hrn := LinearMap.finrank_range_add_finrank_ker Φ
  have hrle : Module.finrank ℝ (LinearMap.range Φ) ≤ Module.finrank ℝ W := by
    calc Module.finrank ℝ (LinearMap.range Φ)
        ≤ Module.finrank ℝ (Fin (Module.finrank ℝ W) → ℝ) := Submodule.finrank_le _
      _ = Module.finrank ℝ W := Module.finrank_fin_fun ℝ
  have hsum_ge : Module.finrank ℝ (Fin p → ℝ) ≤
      Module.finrank ℝ W + Module.finrank ℝ (dotOrtho W) := by
    rw [← hker]; omega
  have hsup_eq : W ⊔ dotOrtho W = ⊤ := by
    apply Submodule.eq_top_of_finrank_eq
    have hinf : Module.finrank ℝ ↥(W ⊓ dotOrtho W) = 0 := by
      rw [hdisj.eq_bot]; exact finrank_bot ℝ (Fin p → ℝ)
    have hmod := Submodule.finrank_sup_add_finrank_inf_eq W (dotOrtho W)
    have hle : Module.finrank ℝ ↥(W ⊔ dotOrtho W) ≤ Module.finrank ℝ (Fin p → ℝ) :=
      Submodule.finrank_le _
    omega
  exact ⟨hdisj, codisjoint_iff.mpr hsup_eq⟩

/-- Existence of the Moore-Penrose pseudoinverse for every real square matrix `A`, constructed via
orthogonal complements of `ker A` and `range A`. -/
private lemma exists_isMoorePenrose {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) :
    ∃ B : Matrix (Fin p) (Fin p) ℝ, IsMoorePenrose A B := by
  let L : (Fin p → ℝ) →ₗ[ℝ] (Fin p → ℝ) := Matrix.mulVecLin A
  let K : Submodule ℝ (Fin p → ℝ) := LinearMap.ker L
  let Kperp : Submodule ℝ (Fin p → ℝ) := dotOrtho K
  let R : Submodule ℝ (Fin p → ℝ) := LinearMap.range L
  let Rperp : Submodule ℝ (Fin p → ℝ) := dotOrtho R
  have hK : IsCompl K Kperp := isCompl_dotOrtho K
  have hR : IsCompl R Rperp := isCompl_dotOrtho R
  let Lrest : Kperp →ₗ[ℝ] R :=
    { toFun := fun x => ⟨L x.1, ⟨x.1, rfl⟩⟩
      map_add' := fun x y => Subtype.ext (map_add L x.1 y.1)
      map_smul' := fun c x => Subtype.ext (map_smul L c x.1) }
  have hLrest_inj : Function.Injective Lrest := by
    rw [injective_iff_map_eq_zero]
    intro x hx
    have hLx : L x.1 = 0 := congrArg Subtype.val hx
    have hxK : x.1 ∈ K := hLx
    have h0 : x.1 = 0 := by
      have : x.1 ∈ K ⊓ Kperp := ⟨hxK, x.2⟩
      rwa [hK.inf_eq_bot, Submodule.mem_bot] at this
    exact Subtype.ext h0
  have hLrest_surj : Function.Surjective Lrest := by
    rintro ⟨y, ⟨x, rfl⟩⟩
    have hx : x ∈ K ⊔ Kperp := by rw [hK.sup_eq_top]; trivial
    obtain ⟨k, hk, w, hw, rfl⟩ := Submodule.mem_sup.mp hx
    refine ⟨⟨w, hw⟩, Subtype.ext ?_⟩
    show L w = L (k + w)
    have hLk : L k = 0 := hk
    rw [map_add, hLk, zero_add]
  let e : Kperp ≃ₗ[ℝ] R := LinearEquiv.ofBijective Lrest ⟨hLrest_inj, hLrest_surj⟩
  let projR : (Fin p → ℝ) →ₗ[ℝ] R := Submodule.linearProjOfIsCompl R Rperp hR
  let M : (Fin p → ℝ) →ₗ[ℝ] (Fin p → ℝ) := (Kperp.subtype.comp e.symm.toLinearMap).comp projR
  let B : Matrix (Fin p) (Fin p) ℝ := LinearMap.toMatrix' M
  have hBM : ∀ y, B *ᵥ y = M y := fun y =>
    congrArg (fun f : (Fin p → ℝ) →ₗ[ℝ] (Fin p → ℝ) => f y) (Matrix.toLin'_toMatrix' M)
  have hL_eq : ∀ x, L x = A *ᵥ x := fun _ => rfl
  have hprojR_mem : ∀ (r : R), projR r.1 = r := Submodule.linearProjOfIsCompl_apply_left hR
  have hprojR_perp : ∀ u ∈ Rperp, projR u = 0 := fun u hu =>
    Submodule.linearProjOfIsCompl_apply_right hR ⟨u, hu⟩
  have hLM : ∀ y : Fin p → ℝ, L (M y) = (projR y).1 := fun y => by
    change (Lrest (e.symm (projR y))).1 = (projR y).1
    have := e.apply_symm_apply (projR y)
    exact congrArg Subtype.val this
  let projKperp : (Fin p → ℝ) →ₗ[ℝ] Kperp := Submodule.linearProjOfIsCompl Kperp K hK.symm
  have hML : ∀ x : Fin p → ℝ, M (L x) = (projKperp x).1 := fun x => by
    have hx : x ∈ K ⊔ Kperp := by rw [hK.sup_eq_top]; trivial
    obtain ⟨k, hk, w, hw, rfl⟩ := Submodule.mem_sup.mp hx
    have hLk : L k = 0 := hk
    have h1 : projKperp (k + w) = ⟨w, hw⟩ := by
      rw [map_add, Submodule.linearProjOfIsCompl_apply_right hK.symm ⟨k, hk⟩, zero_add,
        Submodule.linearProjOfIsCompl_apply_left hK.symm ⟨w, hw⟩]
    rw [h1, map_add, hLk, zero_add]
    change (e.symm (projR (e ⟨w, hw⟩).1)).1 = w
    rw [hprojR_mem (e ⟨w, hw⟩), e.symm_apply_apply]
  have hsymm_of_dot : ∀ (C : Matrix (Fin p) (Fin p) ℝ),
      (∀ x y : Fin p → ℝ, dotProduct x (C *ᵥ y) = dotProduct (C *ᵥ x) y) → Cᵀ = C := by
    intro C hC
    ext i j
    have := hC (Pi.single j (1 : ℝ)) (Pi.single i (1 : ℝ))
    simpa [Matrix.transpose_apply, Matrix.mulVec_single_one, dotProduct_single, single_dotProduct] using this
  refine ⟨B, ?_, ?_, ?_, ?_⟩
  · apply Matrix.mulVec_injective
    ext x
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, hBM, ← hL_eq, ← hL_eq, hLM,
      hprojR_mem ⟨L x, ⟨x, rfl⟩⟩]
  · apply Matrix.mulVec_injective
    funext y
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, hBM, hBM, ← hL_eq, hLM]
    simp only [M, LinearMap.comp_apply, hprojR_mem]
  · refine hsymm_of_dot (A * B) fun x y => ?_
    have hx : x ∈ R ⊔ Rperp := by rw [hR.sup_eq_top]; trivial
    have hy : y ∈ R ⊔ Rperp := by rw [hR.sup_eq_top]; trivial
    obtain ⟨rx, hrx, ux, hux, rfl⟩ := Submodule.mem_sup.mp hx
    obtain ⟨ry, hry, uy, huy, rfl⟩ := Submodule.mem_sup.mp hy
    have hAB : ∀ (r : Fin p → ℝ) (hr : r ∈ R) (u : Fin p → ℝ) (hu : u ∈ Rperp),
        (A * B) *ᵥ (r + u) = r := fun r hr u hu => by
      rw [← Matrix.mulVec_mulVec, hBM, ← hL_eq, hLM, map_add, hprojR_mem ⟨r, hr⟩,
        hprojR_perp u hu, add_zero]
    rw [hAB rx hrx ux hux, hAB ry hry uy huy, add_dotProduct, dotProduct_add,
      hux ry hry, dotProduct_comm rx uy, huy rx hrx, add_zero]
  · refine hsymm_of_dot (B * A) fun x y => ?_
    have hx : x ∈ K ⊔ Kperp := by rw [hK.sup_eq_top]; trivial
    have hy : y ∈ K ⊔ Kperp := by rw [hK.sup_eq_top]; trivial
    obtain ⟨kx, hkx, wx, hwx, rfl⟩ := Submodule.mem_sup.mp hx
    obtain ⟨ky, hky, wy, hwy, rfl⟩ := Submodule.mem_sup.mp hy
    have hBA : ∀ (k : Fin p → ℝ) (hk : k ∈ K) (w : Fin p → ℝ) (hw : w ∈ Kperp),
        (B * A) *ᵥ (k + w) = w := fun k hk w hw => by
      rw [← Matrix.mulVec_mulVec, ← hL_eq, hBM, hML, map_add,
        Submodule.linearProjOfIsCompl_apply_right hK.symm ⟨k, hk⟩, zero_add,
        Submodule.linearProjOfIsCompl_apply_left hK.symm ⟨w, hw⟩]
    rw [hBA kx hkx wx hwx, hBA ky hky wy hwy, add_dotProduct, dotProduct_add,
      dotProduct_comm kx wy, hwy kx hkx, hwx ky hky, zero_add]

theorem existsUnique_isMoorePenrose {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) :
    ∃! B : Matrix (Fin p) (Fin p) ℝ, IsMoorePenrose A B := by
  obtain ⟨B, hB⟩ := exists_isMoorePenrose A
  exact ⟨B, hB, fun B' hB' => isMoorePenrose_unique hB' hB⟩

/-- Choice-independent exact Moore-Penrose pseudoinverse on all real `p × p` matrices. -/
noncomputable def moorePenrose {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) : Matrix (Fin p) (Fin p) ℝ :=
  (existsUnique_isMoorePenrose A).choose

theorem isMoorePenrose_moorePenrose {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) :
    IsMoorePenrose A (moorePenrose A) :=
  (existsUnique_isMoorePenrose A).choose_spec.1

lemma moorePenrose_eq_of_isMoorePenrose {p : ℕ} {A B : Matrix (Fin p) (Fin p) ℝ}
    (h : IsMoorePenrose A B) : moorePenrose A = B :=
  isMoorePenrose_unique (isMoorePenrose_moorePenrose A) h

/-- Exact involution identity `(A†)† = A` for every real square matrix `A`. -/
theorem moorePenrose_moorePenrose {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) :
    moorePenrose (moorePenrose A) = A := by
  rcases isMoorePenrose_moorePenrose A with ⟨h1, h2, h3, h4⟩
  exact moorePenrose_eq_of_isMoorePenrose ⟨h2, h1, h4, h3⟩

/-- For any invertible real matrix, `moorePenrose A = A⁻¹`. -/
theorem moorePenrose_eq_inv {p : ℕ} {A : Matrix (Fin p) (Fin p) ℝ} (hA : IsUnit A) :
    moorePenrose A = A⁻¹ := by
  have hdet : IsUnit A.det := (Matrix.isUnit_iff_isUnit_det A).mp hA
  refine moorePenrose_eq_of_isMoorePenrose ⟨?_, ?_, ?_, ?_⟩
  · rw [Matrix.mul_nonsing_inv A hdet, Matrix.one_mul]
  · rw [Matrix.nonsing_inv_mul A hdet, Matrix.one_mul]
  · rw [Matrix.mul_nonsing_inv A hdet, Matrix.transpose_one]
  · rw [Matrix.nonsing_inv_mul A hdet, Matrix.transpose_one]

/-- Exact Tikhonov regularization limit: `(Aᵀ A + (k + 1)⁻¹ I)⁻¹ Aᵀ → A†` as `k → ∞`. -/
theorem tendsto_tikhonov_moorePenrose {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) :
    Tendsto
      (fun k : ℕ => (Aᵀ * A + ((k : ℝ) + 1)⁻¹ • (1 : Matrix (Fin p) (Fin p) ℝ))⁻¹ * Aᵀ)
      atTop (nhds (moorePenrose A)) := by
  set B := moorePenrose A
  rcases isMoorePenrose_moorePenrose A with ⟨h1, h2, h3, h4⟩
  have hM_psd : IsPosSemidef (Aᵀ * A) := isPosSemidef_transpose_mul_self A
  have hAtAB : Aᵀ * A * B = Aᵀ := by
    calc Aᵀ * A * B = Aᵀ * (A * B) := Matrix.mul_assoc _ _ _
      _ = Aᵀ * (A * B)ᵀ := by rw [h3]
      _ = (A * B * A)ᵀ := (Matrix.transpose_mul (A * B) A).symm
      _ = Aᵀ := by rw [h1]
  have hMB : (Aᵀ * A) * (B * Bᵀ * B) = B := by
    calc (Aᵀ * A) * (B * Bᵀ * B)
        = (Aᵀ * A * B) * Bᵀ * B := by simp only [Matrix.mul_assoc]
      _ = Aᵀ * Bᵀ * B := by rw [hAtAB]
      _ = (B * A)ᵀ * B := by rw [Matrix.transpose_mul]
      _ = B * A * B := by rw [h4]
      _ = B := h2
  rw [tendsto_pi_nhds]
  intro i
  rw [tendsto_pi_nhds]
  intro j
  set v : Fin p → ℝ := (B * Bᵀ * B) *ᵥ Pi.single j (1 : ℝ)
  have hbound : ∀ k : ℕ,
      |((Aᵀ * A + ((k : ℝ) + 1)⁻¹ • (1 : Matrix (Fin p) (Fin p) ℝ))⁻¹ * Aᵀ - B) i j| ≤
        2 * ((k : ℝ) + 1)⁻¹ * vecNorm v := by
    intro k
    set eps : ℝ := ((k : ℝ) + 1)⁻¹
    have heps : 0 < eps := by positivity
    set Meps : Matrix (Fin p) (Fin p) ℝ := Aᵀ * A + eps • (1 : Matrix (Fin p) (Fin p) ℝ)
    have hMeps_pd : IsPosDef Meps := hM_psd.add_isPosDef (isPosDef_smul_one heps)
    have hMeps_unit : IsUnit Meps.det := hMeps_pd.isUnit_det
    have hMeps_mul_inv : Meps * Meps⁻¹ = 1 := Matrix.mul_nonsing_inv Meps hMeps_unit
    have hMeps_inv_mul : Meps⁻¹ * Meps = 1 := Matrix.nonsing_inv_mul Meps hMeps_unit
    have hdiff_eq : Meps⁻¹ * Aᵀ - B = -eps • ((1 - eps • Meps⁻¹) * (B * Bᵀ * B)) := by
      have hMeps_diff : Meps * (Meps⁻¹ * Aᵀ - B) = -eps • B := by
        rw [Matrix.mul_sub, ← Matrix.mul_assoc, hMeps_mul_inv, Matrix.one_mul]
        dsimp only [Meps]
        rw [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul, hAtAB, neg_smul]
        abel
      have h1eq : Meps⁻¹ * Aᵀ - B = -eps • (Meps⁻¹ * B) := by
        calc Meps⁻¹ * Aᵀ - B
            = (Meps⁻¹ * Meps) * (Meps⁻¹ * Aᵀ - B) := by rw [hMeps_inv_mul, Matrix.one_mul]
          _ = Meps⁻¹ * (Meps * (Meps⁻¹ * Aᵀ - B)) := Matrix.mul_assoc _ _ _
          _ = Meps⁻¹ * (-eps • B) := by rw [hMeps_diff]
          _ = -eps • (Meps⁻¹ * B) := Matrix.mul_smul _ _ _
      have h2eq : Meps⁻¹ * (Aᵀ * A) = 1 - eps • Meps⁻¹ := by
        have hsum : Meps⁻¹ * (Aᵀ * A) + eps • Meps⁻¹ = 1 := by
          calc Meps⁻¹ * (Aᵀ * A) + eps • Meps⁻¹
              = Meps⁻¹ * (Aᵀ * A) + Meps⁻¹ * (eps • 1) := by
                  rw [Matrix.mul_smul, Matrix.mul_one]
            _ = Meps⁻¹ * (Aᵀ * A + eps • 1) := (Matrix.mul_add _ _ _).symm
            _ = 1 := hMeps_inv_mul
        exact eq_sub_of_add_eq hsum
      calc Meps⁻¹ * Aᵀ - B
          = -eps • (Meps⁻¹ * B) := h1eq
        _ = -eps • (Meps⁻¹ * ((Aᵀ * A) * (B * Bᵀ * B))) := by rw [hMB]
        _ = -eps • ((Meps⁻¹ * (Aᵀ * A)) * (B * Bᵀ * B)) := by simp only [Matrix.mul_assoc]
        _ = -eps • ((1 - eps • Meps⁻¹) * (B * Bᵀ * B)) := by rw [h2eq]
    set z : Fin p → ℝ := (eps • Meps⁻¹) *ᵥ v
    have hz_le : vecNorm z ≤ vecNorm v := by
      have hMeps_z : Meps *ᵥ z = eps • v := by
        simp only [z, Matrix.smul_mulVec, Matrix.mulVec_smul, Matrix.mulVec_mulVec, hMeps_mul_inv,
          Matrix.one_mulVec]
      have hpsd_z : 0 ≤ dotProduct z ((Aᵀ * A) *ᵥ z) := hM_psd.2 z
      have hiden : dotProduct z ((Aᵀ * A) *ᵥ z) + eps * vecSq z = eps * dotProduct z v := by
        calc dotProduct z ((Aᵀ * A) *ᵥ z) + eps * vecSq z
            = dotProduct z ((Aᵀ * A + eps • 1) *ᵥ z) := by
                simp only [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec,
                  dotProduct_add, dotProduct_smul, smul_eq_mul, vecSq]
          _ = dotProduct z (eps • v) := by rw [hMeps_z]
          _ = eps * dotProduct z v := by rw [dotProduct_smul, smul_eq_mul]
      have hsq_le : vecSq z ≤ vecNorm z * vecNorm v := by
        have h1 : eps * vecSq z ≤ eps * dotProduct z v := by linarith
        have h2 : vecSq z ≤ dotProduct z v := le_of_mul_le_mul_left h1 heps
        exact le_trans h2 (le_trans (le_abs_self _) (abs_dotProduct_le_vecNorm_mul z v))
      rw [← vecNorm_sq z] at hsq_le
      nlinarith [vecNorm_nonneg z, vecNorm_nonneg v]
    have hcol : ((Meps⁻¹ * Aᵀ - B) *ᵥ Pi.single j (1 : ℝ)) i = (Meps⁻¹ * Aᵀ - B) i j := by
      simp
    have hcol_eq : (Meps⁻¹ * Aᵀ - B) *ᵥ Pi.single j (1 : ℝ) = (-eps) • (v - z) := by
      rw [hdiff_eq, Matrix.smul_mulVec, ← Matrix.mulVec_mulVec]
      show (-eps) • ((1 - eps • Meps⁻¹) *ᵥ v) = (-eps) • (v - z)
      rw [Matrix.sub_mulVec, Matrix.one_mulVec]
    have hvn_sub : vecNorm (v - z) ≤ 2 * vecNorm v := by
      have hneg : vecNorm (-z) = vecNorm z := by
        have := vecNorm_smul (-1 : ℝ) z
        simpa using this
      have htri : vecNorm (v - z) ≤ vecNorm v + vecNorm z := by
        calc vecNorm (v - z) = vecNorm (v + (-z)) := by rw [sub_eq_add_neg]
          _ ≤ vecNorm v + vecNorm (-z) := vecNorm_add_le v (-z)
          _ = vecNorm v + vecNorm z := by rw [hneg]
      linarith
    calc |(Meps⁻¹ * Aᵀ - B) i j|
        = |((Meps⁻¹ * Aᵀ - B) *ᵥ Pi.single j (1 : ℝ)) i| := by rw [hcol]
      _ ≤ vecNorm ((Meps⁻¹ * Aᵀ - B) *ᵥ Pi.single j (1 : ℝ)) := abs_apply_le_vecNorm _ i
      _ = vecNorm ((-eps) • (v - z)) := by rw [hcol_eq]
      _ = |-eps| * vecNorm (v - z) := vecNorm_smul (-eps) (v - z)
      _ = eps * vecNorm (v - z) := by rw [abs_neg, abs_of_pos heps]
      _ ≤ eps * (2 * vecNorm v) := mul_le_mul_of_nonneg_left hvn_sub heps.le
      _ = 2 * eps * vecNorm v := by ring
  have hzero : Tendsto (fun k : ℕ => 2 * ((k : ℝ) + 1)⁻¹ * vecNorm v) atTop (nhds 0) := by
    have hinv : Tendsto (fun k : ℕ => ((k : ℝ) + 1)⁻¹) atTop (nhds (0 : ℝ)) :=
      tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds)
    simpa using (tendsto_const_nhds.mul hinv).mul_const (vecNorm v)
  rw [Metric.tendsto_atTop] at hzero ⊢
  intro δ hδ
  obtain ⟨N, hN⟩ := hzero δ hδ
  refine ⟨N, fun k hk => ?_⟩
  have hNk := hN k hk
  have hnonneg : 0 ≤ 2 * ((k : ℝ) + 1)⁻¹ * vecNorm v :=
    mul_nonneg (mul_nonneg (by norm_num) (by positivity)) (vecNorm_nonneg v)
  rw [Real.dist_eq, sub_zero, abs_of_nonneg hnonneg] at hNk
  rw [Real.dist_eq]
  exact lt_of_le_of_lt (hbound k) hNk

/-- Continuity of each Tikhonov approximant (showing `moorePenrose` is Baire class 1). -/
theorem continuous_tikhonov_approx {p : ℕ} (k : ℕ) :
    Continuous (fun A : Matrix (Fin p) (Fin p) ℝ =>
      (Aᵀ * A + ((k : ℝ) + 1)⁻¹ • (1 : Matrix (Fin p) (Fin p) ℝ))⁻¹ * Aᵀ) := by
  have hcont_M : Continuous (fun A : Matrix (Fin p) (Fin p) ℝ =>
      Aᵀ * A + ((k : ℝ) + 1)⁻¹ • (1 : Matrix (Fin p) (Fin p) ℝ)) :=
    (continuous_matrix_mul.comp (continuous_matrix_transpose.prodMk continuous_id)).add
      continuous_const
  have hunit : ∀ A : Matrix (Fin p) (Fin p) ℝ,
      IsUnit (Aᵀ * A + ((k : ℝ) + 1)⁻¹ • (1 : Matrix (Fin p) (Fin p) ℝ)).det := fun A =>
    ((isPosSemidef_transpose_mul_self A).add_isPosDef (isPosDef_smul_one (by positivity))).isUnit_det
  have hcont_inv : Continuous (fun A : Matrix (Fin p) (Fin p) ℝ =>
      (Aᵀ * A + ((k : ℝ) + 1)⁻¹ • (1 : Matrix (Fin p) (Fin p) ℝ))⁻¹) := by
    have hinv_eq : (fun A : Matrix (Fin p) (Fin p) ℝ =>
        (Aᵀ * A + ((k : ℝ) + 1)⁻¹ • (1 : Matrix (Fin p) (Fin p) ℝ))⁻¹) =
        fun A =>
          ((Aᵀ * A + ((k : ℝ) + 1)⁻¹ • (1 : Matrix (Fin p) (Fin p) ℝ)).det)⁻¹ •
            (Aᵀ * A + ((k : ℝ) + 1)⁻¹ • (1 : Matrix (Fin p) (Fin p) ℝ)).adjugate := by
      ext A i j
      rw [Matrix.inv_def, Ring.inverse_eq_inv']
    rw [hinv_eq]
    refine Continuous.smul ?_ (continuous_matrix_adjugate.comp hcont_M)
    exact Continuous.inv₀ (continuous_matrix_det.comp hcont_M) fun A =>
      isUnit_iff_ne_zero.mp (hunit A)
  exact continuous_matrix_mul.comp (hcont_inv.prodMk continuous_matrix_transpose)

/-- Sample covariance matrix `S_n = (1 / n) ∑_{i=1}^n X_i X_iᵀ`. -/
noncomputable def sampleCov {n p : ℕ} (X : Fin n → (Fin p → ℝ)) : Matrix (Fin p) (Fin p) ℝ :=
  ((n : ℝ)⁻¹) • ∑ i : Fin n, Matrix.vecMulVec (X i) (X i)

lemma sampleCov_apply {n p : ℕ} (X : Fin n → (Fin p → ℝ)) (j k : Fin p) :
    sampleCov X j k = (n : ℝ)⁻¹ * ∑ i : Fin n, X i j * X i k := by
  simp [sampleCov, Matrix.vecMulVec_apply, Matrix.sum_apply, smul_eq_mul]

lemma sampleCov_isPosSemidef {n p : ℕ} (X : Fin n → (Fin p → ℝ)) :
    IsPosSemidef (sampleCov X) :=
  (isPosSemidef_sum Finset.univ (fun i => Matrix.vecMulVec (X i) (X i))
    fun i _ => isPosSemidef_vecMulVec_self (X i)).smul (by positivity)

/-- Deterministic singularity in the high-dimensional regime `p > n`:
`det (sampleCov X) = 0` for every realization `X : Fin n → (Fin p → ℝ)`. -/
theorem det_sampleCov_eq_zero_of_lt {n p : ℕ} (hnp : n < p) (X : Fin n → (Fin p → ℝ)) :
    (sampleCov X).det = 0 := by
  let M : Matrix (Fin n) (Fin p) ℝ := Matrix.of X
  have hrk := LinearMap.finrank_range_add_finrank_ker (Matrix.mulVecLin M)
  have hrange_le : Module.finrank ℝ (LinearMap.range (Matrix.mulVecLin M)) ≤ n := by
    calc Module.finrank ℝ (LinearMap.range (Matrix.mulVecLin M))
        ≤ Module.finrank ℝ (Fin n → ℝ) := Submodule.finrank_le _
      _ = n := Module.finrank_fin_fun ℝ
  have hdom : Module.finrank ℝ (Fin p → ℝ) = p := Module.finrank_fin_fun ℝ
  have hker_pos : 0 < Module.finrank ℝ (LinearMap.ker (Matrix.mulVecLin M)) := by omega
  have hker_ne : LinearMap.ker (Matrix.mulVecLin M) ≠ ⊥ := by
    intro hbot
    rw [hbot, finrank_bot] at hker_pos
    exact lt_irrefl 0 hker_pos
  obtain ⟨v, hv_ker, hv_ne⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hker_ne
  have hMv : M *ᵥ v = 0 := hv_ker
  have hSv : sampleCov X *ᵥ v = 0 := by
    ext j
    simp only [Matrix.mulVec, dotProduct, sampleCov_apply, Pi.zero_apply]
    calc ∑ k : Fin p, ((n : ℝ)⁻¹ * ∑ i : Fin n, X i j * X i k) * v k
        = (n : ℝ)⁻¹ * ∑ i : Fin n, X i j * ∑ k : Fin p, X i k * v k := by
          simp_rw [mul_assoc, ← Finset.mul_sum, Finset.sum_mul]
          congr 1
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun i _ => ?_
          simp_rw [mul_assoc, ← Finset.mul_sum]
      _ = 0 := by
          have hrow : ∀ i : Fin n, ∑ k : Fin p, X i k * v k = 0 := fun i => by
            simpa [M, Matrix.mulVec, dotProduct] using congrFun hMv i
          simp [hrow]
  by_contra hdet
  have hunit : IsUnit (sampleCov X).det := isUnit_iff_ne_zero.mpr hdet
  have hv0 : v = 0 := by
    calc v = (1 : Matrix (Fin p) (Fin p) ℝ) *ᵥ v := (Matrix.one_mulVec v).symm
      _ = ((sampleCov X)⁻¹ * sampleCov X) *ᵥ v := by rw [Matrix.nonsing_inv_mul _ hunit]
      _ = (sampleCov X)⁻¹ *ᵥ (sampleCov X *ᵥ v) := (Matrix.mulVec_mulVec _ _ _).symm
      _ = (sampleCov X)⁻¹ *ᵥ 0 := by rw [hSv]
      _ = 0 := Matrix.mulVec_zero _
  exact hv_ne hv0

/-- Spectral class condition at dimension `p`: `m I ⪯ Sig ⪯ M I` (equivalently, `Sig` is symmetric
with Rayleigh quotient and all eigenvalues in `[m, M]`). -/
def InSpectralBounds (m M : ℝ) {p : ℕ} (Sig : Matrix (Fin p) (Fin p) ℝ) : Prop :=
  IsPosSemidef (Sig - m • (1 : Matrix (Fin p) (Fin p) ℝ)) ∧
  IsPosSemidef (M • (1 : Matrix (Fin p) (Fin p) ℝ) - Sig)

/-- Spectral class `𝒞_{[m, M]}` of covariance matrix sequences `(Sig_n)_{n ∈ ℕ}`. -/
def InSpectralClass (p : ℕ → ℕ) (m M : ℝ)
    (Sig : ∀ n, Matrix (Fin (p n)) (Fin (p n)) ℝ) : Prop :=
  ∀ n, InSpectralBounds m M (Sig n)

lemma inSpectralBounds_isPosDef {p : ℕ} {m M : ℝ} (hm : 0 < m)
    {Sig : Matrix (Fin p) (Fin p) ℝ} (h : InSpectralBounds m M Sig) : IsPosDef Sig := by
  have heq : Sig = (Sig - m • (1 : Matrix (Fin p) (Fin p) ℝ)) + m • (1 : Matrix (Fin p) (Fin p) ℝ) :=
    (sub_add_cancel Sig _).symm
  rw [heq]
  exact h.1.add_isPosDef (isPosDef_smul_one hm)

/-- Every real eigenvalue of a matrix in `InSpectralBounds m M` lies in `[m, M]`. -/
lemma inSpectralBounds_eigenvalue_mem {p : ℕ} {m M lam : ℝ}
    {Sig : Matrix (Fin p) (Fin p) ℝ} (h : InSpectralBounds m M Sig)
    {v : Fin p → ℝ} (hv : v ≠ 0) (heig : Sig *ᵥ v = lam • v) :
    m ≤ lam ∧ lam ≤ M := by
  have hvp : 0 < dotProduct v v := vecSq_pos_of_ne_zero hv
  have hlo := h.1.2 v
  have hhi := h.2.2 v
  simp only [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec,
    heig, dotProduct_sub, dotProduct_smul, smul_eq_mul, sub_nonneg] at hlo hhi
  constructor <;> nlinarith

lemma inSpectralBounds_diagonal {p : ℕ} {m M : ℝ}
    {d : Fin p → ℝ} (hd : ∀ i, m ≤ d i ∧ d i ≤ M) :
    InSpectralBounds m M (Matrix.diagonal d) := by
  have h1 : Matrix.diagonal d - m • (1 : Matrix (Fin p) (Fin p) ℝ) =
      Matrix.diagonal (fun i => d i - m) := by
    ext i j; by_cases hij : i = j <;> simp [hij]
  have h2 : M • (1 : Matrix (Fin p) (Fin p) ℝ) - Matrix.diagonal d =
      Matrix.diagonal (fun i => M - d i) := by
    ext i j; by_cases hij : i = j <;> simp [hij]
  rw [InSpectralBounds, h1, h2]
  exact ⟨isPosSemidef_diagonal fun i => sub_nonneg.mpr (hd i).1,
    isPosSemidef_diagonal fun i => sub_nonneg.mpr (hd i).2⟩

lemma inSpectralBounds_smul_one {p : ℕ} {m M s : ℝ} (hms : m ≤ s) (hsM : s ≤ M) :
    InSpectralBounds m M (s • (1 : Matrix (Fin p) (Fin p) ℝ)) := by
  have hdiag : s • (1 : Matrix (Fin p) (Fin p) ℝ) = Matrix.diagonal (fun _ : Fin p => s) := by
    ext i j; simp [Matrix.diagonal_apply, Matrix.one_apply]
  rw [hdiag]
  exact inSpectralBounds_diagonal fun _ => ⟨hms, hsM⟩

/-! ### Section 2: Finite Probability Spaces, Mutual Independence, and Exact Le Cam / Bhattacharyya Engine -/

/-- Expectation of a real-valued function under a finite probability weight `w`. -/
def finExpect {Ω : Type*} [Fintype Ω] (w : Ω → ℝ) (f : Ω → ℝ) : ℝ :=
  ∑ ω : Ω, w ω * f ω

lemma finExpect_le_const {Ω : Type*} [Fintype Ω] {w : Ω → ℝ}
    (hw : ∀ ω, 0 ≤ w ω) (hsum : ∑ ω : Ω, w ω = 1) {f : Ω → ℝ} {C : ℝ}
    (hf : ∀ ω, f ω ≤ C) : finExpect w f ≤ C := by
  unfold finExpect
  calc ∑ ω : Ω, w ω * f ω
      ≤ ∑ ω : Ω, w ω * C := Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hf ω) (hw ω)
    _ = C := by rw [← Finset.sum_mul, hsum, one_mul]

/-- Exact mutual independence of a finite family of random variables `X : ∀ i : ι, Ω → E i`
under probability weights `w : Ω → ℝ`: for every collection of predicates `P i : E i → Prop`,
`ℙ(∀ i, P i (X i)) = ∏ i, ℙ(P i (X i))`. -/
def FinMutuallyIndep {Ω ι : Type*} [Fintype Ω] [Fintype ι] (w : Ω → ℝ)
    {E : ι → Type*} (X : ∀ i : ι, Ω → E i) : Prop :=
  ∀ (P : ∀ i : ι, E i → Prop) [∀ i, DecidablePred (P i)],
    (∑ ω : Ω, if (∀ i, P i (X i ω)) then w ω else 0) =
    ∏ i : ι, (∑ ω : Ω, if P i (X i ω) then w ω else 0)

/-- Coordinate functions on a finite product probability space are mutually independent. -/
theorem finMutuallyIndep_pi {ι : Type*} [Fintype ι] [DecidableEq ι]
    {α : ι → Type*} [∀ i, Fintype (α i)]
    (w : ∀ i, α i → ℝ) (hsum : ∀ i, ∑ a : α i, w i a = 1)
    {E : ι → Type*} (f : ∀ i, α i → E i) :
    FinMutuallyIndep (fun x : ∀ i, α i => ∏ i, w i (x i)) (fun i x => f i (x i)) := by
  intro P _
  -- First compute the marginal probability for a single coordinate `i₀`.
  have hmarg : ∀ i₀ : ι,
      (∑ x : ∀ i, α i, if P i₀ (f i₀ (x i₀)) then ∏ i, w i (x i) else 0) =
      ∑ a : α i₀, if P i₀ (f i₀ a) then w i₀ a else 0 := by
    intro i₀
    let g : ∀ i, α i → ℝ := fun i a =>
      if h : i = i₀ then (if P i₀ (f i₀ (h ▸ a)) then w i a else 0) else w i a
    have hprod : ∀ x : ∀ i, α i,
        (if P i₀ (f i₀ (x i₀)) then ∏ i, w i (x i) else 0) = ∏ i, g i (x i) := by
      intro x
      by_cases hP : P i₀ (f i₀ (x i₀))
      · rw [if_pos hP]
        refine Finset.prod_congr rfl fun i _ => ?_
        dsimp only [g]
        split_ifs with hi hPi
        · rfl
        · subst hi; exact (hPi hP).elim
        · rfl
      · rw [if_neg hP]
        symm
        refine Finset.prod_eq_zero (Finset.mem_univ i₀) ?_
        simp [g, hP]
    simp_rw [hprod, ← Fintype.prod_sum]
    rw [Finset.prod_eq_single i₀]
    · refine Finset.sum_congr rfl fun a _ => ?_
      simp [g]
    · intro i _ hi
      have hgi : ∀ a : α i, g i a = w i a := fun a => by simp [g, hi]
      simp_rw [hgi]
      exact hsum i
    · intro h; exact (h (Finset.mem_univ i₀)).elim
  simp_rw [hmarg]
  rw [Fintype.prod_sum]
  refine Finset.sum_congr rfl fun x _ => ?_
  by_cases hall : ∀ i, P i (f i (x i))
  · rw [if_pos hall]
    symm
    refine Finset.prod_congr rfl fun i _ => if_pos (hall i)
  · rw [if_neg hall]
    push_neg at hall
    obtain ⟨i₀, hi₀⟩ := hall
    symm
    refine Finset.prod_eq_zero (Finset.mem_univ i₀) (if_neg hi₀)

/-- Product weights sum to 1 when each factor weight sums to 1. -/
lemma sum_prod_weights_eq_one {ι : Type*} [Fintype ι] [DecidableEq ι]
    {α : ι → Type*} [∀ i, Fintype (α i)]
    (w : ∀ i, α i → ℝ) (hsum : ∀ i, ∑ a : α i, w i a = 1) :
    ∑ x : ∀ i, α i, ∏ i, w i (x i) = 1 := by
  rw [← Fintype.prod_sum]
  simp [hsum]

/-- Marginal expectation of a function of a single coordinate on a product space. -/
lemma finExpect_pi_coord {ι : Type*} [Fintype ι] [DecidableEq ι]
    {α : ι → Type*} [∀ i, Fintype (α i)]
    (w : ∀ i, α i → ℝ) (hsum : ∀ i, ∑ a : α i, w i a = 1)
    (i₀ : ι) (g : α i₀ → ℝ) :
    finExpect (fun x : ∀ i, α i => ∏ i, w i (x i)) (fun x => g (x i₀)) =
    finExpect (w i₀) g := by
  unfold finExpect
  let h : ∀ i, α i → ℝ := fun i a =>
    if e : i = i₀ then w i a * g (e ▸ a) else w i a
  have hterm : ∀ x : ∀ i, α i, (∏ i, w i (x i)) * g (x i₀) = ∏ i, h i (x i) := by
    intro x
    rw [← Finset.mul_prod_erase Finset.univ (fun i => w i (x i)) (Finset.mem_univ i₀),
      ← Finset.mul_prod_erase Finset.univ (fun i => h i (x i)) (Finset.mem_univ i₀)]
    have h0 : h i₀ (x i₀) = w i₀ (x i₀) * g (x i₀) := by simp [h]
    rw [h0]
    have hrest : ∏ i ∈ Finset.univ.erase i₀, w i (x i) =
        ∏ i ∈ Finset.univ.erase i₀, h i (x i) := by
      refine Finset.prod_congr rfl fun i hi => ?_
      have hne : i ≠ i₀ := Finset.ne_of_mem_erase hi
      simp [h, hne]
    rw [hrest]
    ring
  simp_rw [hterm, ← Fintype.prod_sum]
  rw [Finset.prod_eq_single i₀]
  · refine Finset.sum_congr rfl fun a _ => by simp [h]
  · intro i _ hi
    have hhi : ∀ a : α i, h i a = w i a := fun a => by simp [h, hi]
    simp_rw [hhi]
    exact hsum i
  · intro hmem; exact (hmem (Finset.mem_univ i₀)).elim

/-- Expectation of a product of two distinct coordinate functions factors on a product space. -/
lemma finExpect_pi_mul_distinct {ι : Type*} [Fintype ι] [DecidableEq ι]
    {α : ι → Type*} [∀ i, Fintype (α i)]
    (w : ∀ i, α i → ℝ) (hsum : ∀ i, ∑ a : α i, w i a = 1)
    {i₁ i₂ : ι} (hne : i₁ ≠ i₂) (g₁ : α i₁ → ℝ) (g₂ : α i₂ → ℝ) :
    finExpect (fun x : ∀ i, α i => ∏ i, w i (x i)) (fun x => g₁ (x i₁) * g₂ (x i₂)) =
    finExpect (w i₁) g₁ * finExpect (w i₂) g₂ := by
  unfold finExpect
  let h : ∀ i, α i → ℝ := fun i a =>
    if e1 : i = i₁ then w i a * g₁ (e1 ▸ a)
    else if e2 : i = i₂ then w i a * g₂ (e2 ▸ a)
    else w i a
  have hterm : ∀ x : ∀ i, α i,
      (∏ i, w i (x i)) * (g₁ (x i₁) * g₂ (x i₂)) = ∏ i, h i (x i) := by
    intro x
    have hi2_mem : i₂ ∈ Finset.univ.erase i₁ := Finset.mem_erase.mpr ⟨hne.symm, Finset.mem_univ i₂⟩
    rw [← Finset.mul_prod_erase Finset.univ (fun i => w i (x i)) (Finset.mem_univ i₁),
      ← Finset.mul_prod_erase (Finset.univ.erase i₁) (fun i => w i (x i)) hi2_mem,
      ← Finset.mul_prod_erase Finset.univ (fun i => h i (x i)) (Finset.mem_univ i₁),
      ← Finset.mul_prod_erase (Finset.univ.erase i₁) (fun i => h i (x i)) hi2_mem]
    have h1 : h i₁ (x i₁) = w i₁ (x i₁) * g₁ (x i₁) := by simp [h]
    have h2 : h i₂ (x i₂) = w i₂ (x i₂) * g₂ (x i₂) := by simp [h, hne.symm]
    have hrest : ∏ i ∈ (Finset.univ.erase i₁).erase i₂, w i (x i) =
        ∏ i ∈ (Finset.univ.erase i₁).erase i₂, h i (x i) := by
      refine Finset.prod_congr rfl fun i hi => ?_
      have hne2 : i ≠ i₂ := Finset.ne_of_mem_erase hi
      have hne1 : i ≠ i₁ := Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hi)
      simp [h, hne1, hne2]
    rw [h1, h2, hrest]
    ring
  simp_rw [hterm, ← Fintype.prod_sum]
  have hi2_mem : i₂ ∈ Finset.univ.erase i₁ := Finset.mem_erase.mpr ⟨hne.symm, Finset.mem_univ i₂⟩
  rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ i₁),
    ← Finset.mul_prod_erase (Finset.univ.erase i₁) _ hi2_mem]
  have hs1 : ∑ a : α i₁, h i₁ a = ∑ a : α i₁, w i₁ a * g₁ a :=
    Finset.sum_congr rfl fun a _ => by simp [h]
  have hs2 : ∑ a : α i₂, h i₂ a = ∑ a : α i₂, w i₂ a * g₂ a :=
    Finset.sum_congr rfl fun a _ => by simp [h, hne.symm]
  have hsrest : ∏ i ∈ (Finset.univ.erase i₁).erase i₂, ∑ a : α i, h i a = 1 := by
    refine Finset.prod_eq_one fun i hi => ?_
    have hne2 : i ≠ i₂ := Finset.ne_of_mem_erase hi
    have hne1 : i ≠ i₁ := Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hi)
    have hhi : ∀ a : α i, h i a = w i a := fun a => by simp [h, hne1, hne2]
    simp_rw [hhi]
    exact hsum i
  rw [hs1, hs2, hsrest, mul_one]

/-- Pointwise scalar completing-the-square inequality:
`a * (u - v₀)^2 + b * (u - v₁)^2 ≥ (a * b / (a + b)) * (v₀ - v₁)^2` for `a, b ≥ 0`. -/
lemma weighted_sq_lower_bound {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (u v₀ v₁ : ℝ) :
    (a * b / (a + b)) * (v₀ - v₁) ^ 2 ≤ a * (u - v₀) ^ 2 + b * (u - v₁) ^ 2 := by
  by_cases hab : a + b = 0
  · rw [hab, div_zero, zero_mul]
    exact add_nonneg (mul_nonneg ha (sq_nonneg _)) (mul_nonneg hb (sq_nonneg _))
  · have hab_pos : 0 < a + b := lt_of_le_of_ne (add_nonneg ha hb) (Ne.symm hab)
    rw [div_mul_eq_mul_div, div_le_iff₀ hab_pos]
    have hid : (a * (u - v₀) ^ 2 + b * (u - v₁) ^ 2) * (a + b) - a * b * (v₀ - v₁) ^ 2 =
        (a * (u - v₀) + b * (u - v₁)) ^ 2 := by ring
    nlinarith [sq_nonneg (a * (u - v₀) + b * (u - v₁))]

/-- Pointwise Frobenius completing-the-square inequality:
`a * frobSq (X - Θ₀) + b * frobSq (X - Θ₁) ≥ (a * b / (a + b)) * frobSq (Θ₀ - Θ₁)`. -/
lemma weighted_frobSq_lower_bound {p : ℕ} {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (X Θ₀ Θ₁ : Matrix (Fin p) (Fin p) ℝ) :
    (a * b / (a + b)) * frobSq (Θ₀ - Θ₁) ≤ a * frobSq (X - Θ₀) + b * frobSq (X - Θ₁) := by
  unfold frobSq
  rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun j _ => ?_
  simpa [Matrix.sub_apply] using weighted_sq_lower_bound ha hb (X i j) (Θ₀ i j) (Θ₁ i j)

/-- Pointwise AM-GM inequality linking harmonic mean to geometric mean:
`2 * √(a * b) ≤ t * (a * b / (a + b)) + t⁻¹ * (a + b)` for `a, b ≥ 0` and `t > 0`. -/
lemma two_sqrt_le_harmonic_amgm {a b t : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (ht : 0 < t) :
    2 * Real.sqrt (a * b) ≤ t * (a * b / (a + b)) + t⁻¹ * (a + b) := by
  by_cases hab : a + b = 0
  · have ha0 : a = 0 := by linarith
    have hb0 : b = 0 := by linarith
    simp [ha0, hb0]
  · have hab_pos : 0 < a + b := lt_of_le_of_ne (add_nonneg ha hb) (Ne.symm hab)
    set r : ℝ := Real.sqrt (a * b)
    have hr2 : r ^ 2 = a * b := Real.sq_sqrt (mul_nonneg ha hb)
    have hts : 0 < t * (a + b) := mul_pos ht hab_pos
    have hdiff : t * (a * b / (a + b)) + t⁻¹ * (a + b) - 2 * r =
        (t * r - (a + b)) ^ 2 / (t * (a + b)) := by
      rw [← hr2]
      field_simp [ht.ne', hab_pos.ne']
      ring
    have hnonneg : 0 ≤ (t * r - (a + b)) ^ 2 / (t * (a + b)) :=
      div_nonneg (sq_nonneg _) hts.le
    linarith

/-- Finite Cauchy-Schwarz harmonic-to-Bhattacharyya lower bound:
for any two probability distributions `p₀, p₁` on a finite type `α`,
`(1/2) * (∑ x, √(p₀ x * p₁ x))^2 ≤ ∑ x, p₀ x * p₁ x / (p₀ x + p₁ x)`. -/
lemma harmonic_sum_ge_half_bhattacharyya_sq {α : Type*} [Fintype α]
    {p₀ p₁ : α → ℝ} (hp₀ : ∀ x, 0 ≤ p₀ x) (hp₁ : ∀ x, 0 ≤ p₁ x)
    (hs₀ : ∑ x : α, p₀ x = 1) (hs₁ : ∑ x : α, p₁ x = 1) :
    (1 / 2 : ℝ) * (∑ x : α, Real.sqrt (p₀ x * p₁ x)) ^ 2 ≤
    ∑ x : α, p₀ x * p₁ x / (p₀ x + p₁ x) := by
  set B : ℝ := ∑ x : α, Real.sqrt (p₀ x * p₁ x)
  set H : ℝ := ∑ x : α, p₀ x * p₁ x / (p₀ x + p₁ x)
  have hB_nonneg : 0 ≤ B := Finset.sum_nonneg fun x _ => Real.sqrt_nonneg _
  have hH_nonneg : 0 ≤ H := Finset.sum_nonneg fun x _ =>
    div_nonneg (mul_nonneg (hp₀ x) (hp₁ x)) (add_nonneg (hp₀ x) (hp₁ x))
  by_cases hB0 : B = 0
  · rw [hB0]; norm_num; exact hH_nonneg
  · have hB_pos : 0 < B := lt_of_le_of_ne hB_nonneg (Ne.symm hB0)
    set t : ℝ := 2 / B
    have ht_pos : 0 < t := div_pos (by norm_num) hB_pos
    have hsum : 2 * B ≤ t * H + 2 * t⁻¹ := by
      have h1 : ∑ x : α, 2 * Real.sqrt (p₀ x * p₁ x) ≤
          ∑ x : α, (t * (p₀ x * p₁ x / (p₀ x + p₁ x)) + t⁻¹ * (p₀ x + p₁ x)) :=
        Finset.sum_le_sum fun x _ => two_sqrt_le_harmonic_amgm (hp₀ x) (hp₁ x) ht_pos
      rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
        Finset.sum_add_distrib, hs₀, hs₁] at h1
      have h2 : t⁻¹ * (1 + 1) = 2 * t⁻¹ := by ring
      linarith
    have hcalc : t * H + 2 * t⁻¹ = (2 / B) * H + B := by
      dsimp only [t]
      field_simp [hB_pos.ne']
    rw [hcalc] at hsum
    have h3 : B ≤ (2 / B) * H := by linarith
    have h4 := mul_le_mul_of_nonneg_left h3 hB_pos.le
    have h5 : B * ((2 / B) * H) = 2 * H := by field_simp [hB_pos.ne']
    rw [h5, ← sq] at h4
    linarith

/-- Finite 2-point Le Cam lower bound under Frobenius squared loss. -/
theorem leCam_frob_lower_bound {α : Type*} [Fintype α] {p : ℕ}
    {p₀ p₁ : α → ℝ} (hp₀ : ∀ x, 0 ≤ p₀ x) (hp₁ : ∀ x, 0 ≤ p₁ x)
    (hs₀ : ∑ x : α, p₀ x = 1) (hs₁ : ∑ x : α, p₁ x = 1)
    (Ψ : α → Matrix (Fin p) (Fin p) ℝ) (Θ₀ Θ₁ : Matrix (Fin p) (Fin p) ℝ) :
    (1 / 2 : ℝ) * frobSq (Θ₀ - Θ₁) * (∑ x : α, Real.sqrt (p₀ x * p₁ x)) ^ 2 ≤
    finExpect p₀ (fun x => frobSq (Ψ x - Θ₀)) + finExpect p₁ (fun x => frobSq (Ψ x - Θ₁)) := by
  unfold finExpect
  rw [← Finset.sum_add_distrib]
  calc (1 / 2 : ℝ) * frobSq (Θ₀ - Θ₁) * (∑ x : α, Real.sqrt (p₀ x * p₁ x)) ^ 2
      = frobSq (Θ₀ - Θ₁) * ((1 / 2 : ℝ) * (∑ x : α, Real.sqrt (p₀ x * p₁ x)) ^ 2) := by ring
    _ ≤ frobSq (Θ₀ - Θ₁) * (∑ x : α, p₀ x * p₁ x / (p₀ x + p₁ x)) :=
        mul_le_mul_of_nonneg_left (harmonic_sum_ge_half_bhattacharyya_sq hp₀ hp₁ hs₀ hs₁)
          (frobSq_nonneg _)
    _ = ∑ x : α, (p₀ x * p₁ x / (p₀ x + p₁ x)) * frobSq (Θ₀ - Θ₁) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun x _ => mul_comm _ _
    _ ≤ ∑ x : α, (p₀ x * frobSq (Ψ x - Θ₀) + p₁ x * frobSq (Ψ x - Θ₁)) :=
        Finset.sum_le_sum fun x _ => weighted_frobSq_lower_bound (hp₀ x) (hp₁ x) (Ψ x) Θ₀ Θ₁

/-- Finite 2-point Le Cam lower bound under scalar squared loss. -/
theorem leCam_sq_lower_bound {α : Type*} [Fintype α]
    {p₀ p₁ : α → ℝ} (hp₀ : ∀ x, 0 ≤ p₀ x) (hp₁ : ∀ x, 0 ≤ p₁ x)
    (hs₀ : ∑ x : α, p₀ x = 1) (hs₁ : ∑ x : α, p₁ x = 1)
    (ψ : α → ℝ) (θ₀ θ₁ : ℝ) :
    (1 / 2 : ℝ) * (θ₀ - θ₁) ^ 2 * (∑ x : α, Real.sqrt (p₀ x * p₁ x)) ^ 2 ≤
    finExpect p₀ (fun x => (ψ x - θ₀) ^ 2) + finExpect p₁ (fun x => (ψ x - θ₁) ^ 2) := by
  unfold finExpect
  rw [← Finset.sum_add_distrib]
  calc (1 / 2 : ℝ) * (θ₀ - θ₁) ^ 2 * (∑ x : α, Real.sqrt (p₀ x * p₁ x)) ^ 2
      = (θ₀ - θ₁) ^ 2 * ((1 / 2 : ℝ) * (∑ x : α, Real.sqrt (p₀ x * p₁ x)) ^ 2) := by ring
    _ ≤ (θ₀ - θ₁) ^ 2 * (∑ x : α, p₀ x * p₁ x / (p₀ x + p₁ x)) :=
        mul_le_mul_of_nonneg_left (harmonic_sum_ge_half_bhattacharyya_sq hp₀ hp₁ hs₀ hs₁)
          (sq_nonneg _)
    _ = ∑ x : α, (p₀ x * p₁ x / (p₀ x + p₁ x)) * (θ₀ - θ₁) ^ 2 := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun x _ => mul_comm _ _
    _ ≤ ∑ x : α, (p₀ x * (ψ x - θ₀) ^ 2 + p₁ x * (ψ x - θ₁) ^ 2) :=
        Finset.sum_le_sum fun x _ => weighted_sq_lower_bound (hp₀ x) (hp₁ x) (ψ x) θ₀ θ₁

/-- Tensorization of Bhattacharyya affinity on `n`-fold i.i.d. product spaces. -/
lemma bhattacharyya_pi {n : ℕ} {α : Type*} [Fintype α]
    {q₀ q₁ : α → ℝ} (hq₀ : ∀ a, 0 ≤ q₀ a) (hq₁ : ∀ a, 0 ≤ q₁ a) :
    ∑ x : Fin n → α, Real.sqrt ((∏ i, q₀ (x i)) * (∏ i, q₁ (x i))) =
    (∑ a : α, Real.sqrt (q₀ a * q₁ a)) ^ n := by
  have hterm : ∀ x : Fin n → α,
      Real.sqrt ((∏ i, q₀ (x i)) * (∏ i, q₁ (x i))) = ∏ i : Fin n, Real.sqrt (q₀ (x i) * q₁ (x i)) := by
    intro x
    rw [← Finset.prod_mul_distrib]
    have hnonneg : ∀ i ∈ (Finset.univ : Finset (Fin n)), 0 ≤ q₀ (x i) * q₁ (x i) :=
      fun i _ => mul_nonneg (hq₀ (x i)) (hq₁ (x i))
    have hsq1 : (Real.sqrt (∏ i : Fin n, q₀ (x i) * q₁ (x i))) ^ 2 =
        ∏ i : Fin n, q₀ (x i) * q₁ (x i) :=
      Real.sq_sqrt (Finset.prod_nonneg hnonneg)
    have hsq2 : (∏ i : Fin n, Real.sqrt (q₀ (x i) * q₁ (x i))) ^ 2 =
        ∏ i : Fin n, q₀ (x i) * q₁ (x i) := by
      rw [← Finset.prod_pow]
      refine Finset.prod_congr rfl fun i hi => Real.sq_sqrt (hnonneg i hi)
    have hn1 : 0 ≤ Real.sqrt (∏ i : Fin n, q₀ (x i) * q₁ (x i)) := Real.sqrt_nonneg _
    have hn2 : 0 ≤ ∏ i : Fin n, Real.sqrt (q₀ (x i) * q₁ (x i)) :=
      Finset.prod_nonneg fun i _ => Real.sqrt_nonneg _
    nlinarith
  simp_rw [hterm]
  rw [← Fintype.prod_sum (fun (_ : Fin n) (a : α) => Real.sqrt (q₀ a * q₁ a)),
    Finset.prod_const, Finset.card_univ, Fintype.card_fin]

/-! ### Section 3: Triangular Scale Distribution, Exact Affinity, and Uniform `L^∞` Bounds -/

/-- Bernoulli's inequality for `x ≤ 1`: `(1 - x)^k ≥ 1 - k * x`. -/
lemma one_sub_mul_le_pow {x : ℝ} (hx1 : x ≤ 1) (k : ℕ) :
    1 - (k : ℝ) * x ≤ (1 - x) ^ k := by
  induction k with
  | zero => simp
  | succ k ih =>
    have h1mx : 0 ≤ 1 - x := sub_nonneg.mpr hx1
    calc 1 - ((k + 1 : ℕ) : ℝ) * x
        = 1 - (k : ℝ) * x - x := by push_cast; ring
      _ ≤ (1 - (k : ℝ) * x) * (1 - x) := by
          have : (1 - (k : ℝ) * x) * (1 - x) - (1 - (k : ℝ) * x - x) = (k : ℝ) * x ^ 2 := by ring
          nlinarith [mul_nonneg (Nat.cast_nonneg k) (sq_nonneg x)]
      _ ≤ (1 - x) ^ k * (1 - x) := mul_le_mul_of_nonneg_right ih h1mx
      _ = (1 - x) ^ (k + 1) := (pow_succ (1 - x) k).symm

/-- Elementary bound `2^(j - 1) ≤ j!` for all `j ≥ 1`. -/
private lemma two_pow_pred_le_factorial (j : ℕ) (hj : 1 ≤ j) : 2 ^ (j - 1) ≤ Nat.factorial j := by
  induction j with
  | zero => omega
  | succ k ih =>
    cases k with
    | zero => norm_num
    | succ m =>
      have hm : 1 ≤ m + 1 := Nat.succ_le_succ (Nat.zero_le m)
      have h1 := ih hm
      simp only [Nat.add_sub_cancel] at h1 ⊢
      rw [pow_succ, Nat.factorial_succ]
      have h2 : 2 ≤ m + 2 := by omega
      nlinarith

/-- Elementary bound `(1 + 1 / M)^M ≤ 3` for all `M ≥ 1` (no `Real.exp` needed). -/
lemma one_add_inv_pow_le_three {M : ℕ} (hM : 1 ≤ M) :
    (1 + (M : ℝ)⁻¹) ^ M ≤ 3 := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  rw [add_comm, add_pow]
  simp only [one_pow, mul_one]
  -- Bound each binomial term `C(M, j) / M^j ≤ 1 / j!`.
  have hterm : ∀ j ∈ Finset.range (M + 1),
      ((M : ℝ)⁻¹) ^ j * (Nat.choose M j : ℝ) ≤ ((Nat.factorial j : ℝ))⁻¹ := by
    intro j hj
    have hdesc : Nat.choose M j * Nat.factorial j ≤ M ^ j := by
      rw [mul_comm, ← Nat.descFactorial_eq_factorial_mul_choose]
      exact Nat.descFactorial_le_pow M j
    have hdesc_r : (Nat.choose M j : ℝ) * (Nat.factorial j : ℝ) ≤ (M : ℝ) ^ j := by
      exact_mod_cast hdesc
    have hfj : (0 : ℝ) < (Nat.factorial j : ℝ) := Nat.cast_pos.mpr (Nat.factorial_pos j)
    have hMj : (0 : ℝ) < (M : ℝ) ^ j := pow_pos hM_pos j
    rw [inv_pow, inv_mul_eq_div, div_le_iff₀ hMj]
    have h1 : (Nat.choose M j : ℝ) ≤ (M : ℝ) ^ j / (Nat.factorial j : ℝ) :=
      (le_div_iff₀ hfj).mpr hdesc_r
    simpa [div_eq_inv_mul, mul_comm] using h1
  have hsum1 : ∑ j ∈ Finset.range (M + 1), ((M : ℝ)⁻¹) ^ j * (Nat.choose M j : ℝ) ≤
      ∑ j ∈ Finset.range (M + 1), ((Nat.factorial j : ℝ))⁻¹ :=
    Finset.sum_le_sum hterm
  -- Split `j = 0` and bound `1 / j! ≤ (1/2)^(j - 1)` for `j ≥ 1`.
  have hsum2 : ∑ j ∈ Finset.range (M + 1), ((Nat.factorial j : ℝ))⁻¹ ≤ 3 := by
    rw [Finset.sum_range_succ']
    simp only [Nat.factorial_zero, Nat.cast_one, inv_one]
    have hgeom : ∀ k ∈ Finset.range M,
        ((Nat.factorial (k + 1) : ℝ))⁻¹ ≤ ((2 : ℝ)⁻¹) ^ k := by
      intro k _
      have hfac : (2 : ℝ) ^ k ≤ (Nat.factorial (k + 1) : ℝ) := by
        have := two_pow_pred_le_factorial (k + 1) (Nat.succ_le_succ (Nat.zero_le k))
        simpa using (Nat.cast_le (α := ℝ)).mpr this
      rw [inv_pow]
      exact inv_anti₀ (pow_pos (by norm_num : (0 : ℝ) < 2) k) hfac
    have hle : ∑ k ∈ Finset.range M, ((Nat.factorial (k + 1) : ℝ))⁻¹ ≤
        ∑ k ∈ Finset.range M, ((2 : ℝ)⁻¹) ^ k := Finset.sum_le_sum hgeom
    have hgeo_sum : ∑ k ∈ Finset.range M, ((2 : ℝ)⁻¹) ^ k = 2 * (1 - ((2 : ℝ)⁻¹) ^ M) := by
      rw [geom_sum_eq (by norm_num : (2 : ℝ)⁻¹ ≠ 1)]
      ring
    have hpow_nonneg : (0 : ℝ) ≤ ((2 : ℝ)⁻¹) ^ M := by positivity
    linarith
  exact le_trans hsum1 hsum2

/-- Triangular amplitude `ψ_M(k) = min(k, 2 M - k)` on `{0, ..., 2 M}`. -/
def triAmp (M k : ℕ) : ℕ := min k (2 * M - k)

/-- Exact discrete energy identity: `3 * ∑_{k=0}^{2M-1} ψ_M(k)^2 = M * (2 M^2 + 1)`. -/
lemma three_mul_sum_triAmp_sq (M : ℕ) :
    3 * ∑ k ∈ Finset.range (2 * M), (triAmp M k) ^ 2 = M * (2 * M ^ 2 + 1) := by
  induction M with
  | zero => simp [triAmp]
  | succ m ih =>
    -- Split `range (2*(m+1))` as `0`, `1 .. 2m`, `2m+1`; notice `triAmp (m+1) (k+1) = triAmp m k + 1` for `k < 2m`!
    -- Even simpler: prove directly via `∑_{k=0}^{M} k^2` symmetry!
    have hsplit : ∀ N : ℕ,
        ∑ k ∈ Finset.range (2 * N), (triAmp N k) ^ 2 =
        (∑ k ∈ Finset.range N, k ^ 2) + N ^ 2 + ∑ k ∈ Finset.range N, (N - 1 - k) ^ 2 := by
      intro N
      have h1 : 2 * N = N + N := two_mul N
      rw [h1, Finset.sum_range_add]
      have hleft : ∑ k ∈ Finset.range N, (triAmp N k) ^ 2 = ∑ k ∈ Finset.range N, k ^ 2 := by
        refine Finset.sum_congr rfl fun k hk => ?_
        have hlt : k < N := Finset.mem_range.mp hk
        have : triAmp N k = k := min_eq_left (by omega)
        rw [this]
      rw [hleft]
      cases N with
      | zero => simp
      | succ n =>
        rw [Finset.sum_range_succ' (fun x => (triAmp (n + 1) (n + 1 + x)) ^ 2)]
        have h0 : triAmp (n + 1) (n + 1 + 0) = n + 1 := by
          unfold triAmp; omega
        rw [h0]
        have hright : ∑ k ∈ Finset.range n, (triAmp (n + 1) (n + 1 + (k + 1))) ^ 2 =
            ∑ k ∈ Finset.range (n + 1), (n + 1 - 1 - k) ^ 2 := by
          rw [Finset.sum_range_succ]
          simp only [Nat.add_sub_cancel, Nat.sub_self, zero_pow (by norm_num : 2 ≠ 0), add_zero]
          refine Finset.sum_congr rfl fun k hk => ?_
          have hlt : k < n := Finset.mem_range.mp hk
          have : triAmp (n + 1) (n + 1 + (k + 1)) = n - k := by
            unfold triAmp; omega
          rw [this]
        rw [hright]
        ring
    have hrev : ∀ N : ℕ, ∑ k ∈ Finset.range N, (N - 1 - k) ^ 2 = ∑ k ∈ Finset.range N, k ^ 2 := by
      intro N
      rw [← Finset.sum_range_reflect (fun k => k ^ 2) N]
    have hsum_sq : ∀ N : ℕ, 6 * ∑ k ∈ Finset.range N, k ^ 2 = N * (N - 1) * (2 * N - 1) := by
      intro N
      induction N with
      | zero => simp
      | succ n ihn =>
        rw [Finset.sum_range_succ, mul_add, ihn]
        cases n with
        | zero => simp
        | succ r =>
          have h1 : r + 1 - 1 = r := by omega
          have h2 : 2 * (r + 1) - 1 = 2 * r + 1 := by omega
          have h3 : r + 1 + 1 - 1 = r + 1 := by omega
          have h4 : 2 * (r + 1 + 1) - 1 = 2 * r + 3 := by omega
          rw [h1, h2, h3, h4]
          ring
    have htotal := hsplit (m + 1)
    rw [hrev (m + 1)] at htotal
    have h6 := hsum_sq (m + 1)
    have hsub1 : m + 1 - 1 = m := by omega
    have hsub2 : 2 * (m + 1) - 1 = 2 * m + 1 := by omega
    rw [hsub1, hsub2] at h6
    have h2eq : 6 * ∑ k ∈ Finset.range (2 * (m + 1)), (triAmp (m + 1) k) ^ 2 =
        2 * ((m + 1) * (2 * (m + 1) ^ 2 + 1)) := by
      calc 6 * ∑ k ∈ Finset.range (2 * (m + 1)), (triAmp (m + 1) k) ^ 2
          = 2 * (6 * ∑ k ∈ Finset.range (m + 1), k ^ 2) + 6 * (m + 1) ^ 2 := by
              rw [htotal]; ring
        _ = 2 * ((m + 1) * m * (2 * m + 1)) + 6 * (m + 1) ^ 2 := by rw [h6]
        _ = 2 * ((m + 1) * (2 * (m + 1) ^ 2 + 1)) := by ring
    omega

/-- Normalization constant `S_M = ∑_{k=0}^{2M-1} ψ_M(k)^2 = M(2M^2 + 1)/3` (in `ℝ`). -/
noncomputable def triNorm (M : ℕ) : ℝ :=
  ((M * (2 * M ^ 2 + 1) : ℕ) : ℝ) / 3

lemma triNorm_pos {M : ℕ} (hM : 1 ≤ M) : 0 < triNorm M := by
  unfold triNorm
  have : 0 < M * (2 * M ^ 2 + 1) := Nat.mul_pos hM (Nat.succ_pos _)
  exact div_pos (Nat.cast_pos.mpr this) (by norm_num)

/-- Unshifted triangular PMF on `Fin (2 * M)`: `p₀(k) = ψ_M(k + 1)^2 / S_M`. -/
noncomputable def triWeight₀ (M : ℕ) (k : Fin (2 * M)) : ℝ :=
  ((triAmp M (k.1 + 1) : ℝ) ^ 2) / triNorm M

/-- One-step shifted triangular PMF on `Fin (2 * M)`: `p₁(k) = ψ_M(k)^2 / S_M`. -/
noncomputable def triWeight₁ (M : ℕ) (k : Fin (2 * M)) : ℝ :=
  ((triAmp M k.1 : ℝ) ^ 2) / triNorm M

lemma triWeight₀_nonneg {M : ℕ} (hM : 1 ≤ M) (k : Fin (2 * M)) : 0 ≤ triWeight₀ M k :=
  div_nonneg (sq_nonneg _) (triNorm_pos hM).le

lemma triWeight₁_nonneg {M : ℕ} (hM : 1 ≤ M) (k : Fin (2 * M)) : 0 ≤ triWeight₁ M k :=
  div_nonneg (sq_nonneg _) (triNorm_pos hM).le

lemma sum_triAmp_sq_real (M : ℕ) :
    ∑ k ∈ Finset.range (2 * M), (triAmp M k : ℝ) ^ 2 = triNorm M := by
  have h := three_mul_sum_triAmp_sq M
  have hr : (3 : ℝ) * ∑ k ∈ Finset.range (2 * M), (triAmp M k : ℝ) ^ 2 =
      ((M * (2 * M ^ 2 + 1) : ℕ) : ℝ) := by
    exact_mod_cast h
  unfold triNorm
  linarith

lemma sum_triWeight₁_eq_one {M : ℕ} (hM : 1 ≤ M) :
    ∑ k : Fin (2 * M), triWeight₁ M k = 1 := by
  unfold triWeight₁
  simp_rw [div_eq_mul_inv]
  rw [← Finset.sum_mul, ← div_eq_mul_inv,
    Fin.sum_univ_eq_sum_range (fun k => (triAmp M k : ℝ) ^ 2),
    sum_triAmp_sq_real, div_self (triNorm_pos hM).ne']

lemma sum_triWeight₀_eq_one {M : ℕ} (hM : 1 ≤ M) :
    ∑ k : Fin (2 * M), triWeight₀ M k = 1 := by
  unfold triWeight₀
  simp_rw [div_eq_mul_inv]
  rw [← Finset.sum_mul, ← div_eq_mul_inv,
    Fin.sum_univ_eq_sum_range (fun k => (triAmp M (k + 1) : ℝ) ^ 2)]
  -- Note `triAmp M 0 = 0` and `triAmp M (2 * M) = 0`, so shifting by `+1` preserves the sum!
  have hshift : ∑ k ∈ Finset.range (2 * M), (triAmp M (k + 1) : ℝ) ^ 2 =
      ∑ k ∈ Finset.range (2 * M), (triAmp M k : ℝ) ^ 2 := by
    have h1 := Finset.sum_range_succ (fun k => (triAmp M k : ℝ) ^ 2) (2 * M)
    have h2 := Finset.sum_range_succ' (fun k => (triAmp M k : ℝ) ^ 2) (2 * M)
    have hz0 : triAmp M 0 = 0 := by simp [triAmp]
    have hz2 : triAmp M (2 * M) = 0 := by simp [triAmp]
    rw [hz0] at h2
    rw [hz2] at h1
    simp only [Nat.cast_zero, zero_pow (by norm_num : 2 ≠ 0), add_zero] at h1 h2
    linarith
  rw [hshift, sum_triAmp_sq_real, div_self (triNorm_pos hM).ne']

/-- Exact coupling between `triWeight₀` (shifted index `k + 1`) and `triWeight₁`:
for any function `g : Fin (2 * M) → ℝ`,
`∑ k : Fin (2 * M), triWeight₀ M k * g' (k.1 + 1) = ∑ k : Fin (2 * M), triWeight₁ M k * g' k.1`. -/
lemma sum_triWeight₀_shift {M : ℕ} (g : ℕ → ℝ) :
    ∑ k : Fin (2 * M), triWeight₀ M k * g (k.1 + 1) =
    ∑ k : Fin (2 * M), triWeight₁ M k * g k.1 := by
  unfold triWeight₀ triWeight₁
  rw [Fin.sum_univ_eq_sum_range (fun k => ((triAmp M (k + 1) : ℝ) ^ 2) / triNorm M * g (k + 1)),
    Fin.sum_univ_eq_sum_range (fun k => ((triAmp M k : ℝ) ^ 2) / triNorm M * g k)]
  have h1 := Finset.sum_range_succ (fun k => ((triAmp M k : ℝ) ^ 2) / triNorm M * g k) (2 * M)
  have h2 := Finset.sum_range_succ' (fun k => ((triAmp M k : ℝ) ^ 2) / triNorm M * g k) (2 * M)
  have hz0 : triAmp M 0 = 0 := by simp [triAmp]
  have hz2 : triAmp M (2 * M) = 0 := by simp [triAmp]
  rw [hz0] at h2
  rw [hz2] at h1
  simp only [Nat.cast_zero, zero_pow (by norm_num : 2 ≠ 0), zero_div, zero_mul, add_zero] at h1 h2
  linarith

/-- Exact Bhattacharyya affinity between `triWeight₀ M` and `triWeight₁ M`:
`∑ k, √(triWeight₀ M k * triWeight₁ M k) = 1 - 3 / (2 M^2 + 1)`. -/
lemma tri_bhattacharyya_exact {M : ℕ} (hM : 1 ≤ M) :
    ∑ k : Fin (2 * M), Real.sqrt (triWeight₀ M k * triWeight₁ M k) =
    1 - 3 / (2 * (M : ℝ) ^ 2 + 1) := by
  have hS : 0 < triNorm M := triNorm_pos hM
  have hterm : ∀ k : Fin (2 * M),
      Real.sqrt (triWeight₀ M k * triWeight₁ M k) =
      ((triAmp M (k.1 + 1) : ℝ) * (triAmp M k.1 : ℝ)) / triNorm M := by
    intro k
    unfold triWeight₀ triWeight₁
    have ha : 0 ≤ (triAmp M (k.1 + 1) : ℝ) := Nat.cast_nonneg _
    have hb : 0 ≤ (triAmp M k.1 : ℝ) := Nat.cast_nonneg _
    have hprod : ((triAmp M (k.1 + 1) : ℝ) ^ 2 / triNorm M) *
        ((triAmp M k.1 : ℝ) ^ 2 / triNorm M) =
        (((triAmp M (k.1 + 1) : ℝ) * (triAmp M k.1 : ℝ)) / triNorm M) ^ 2 := by
      field_simp [hS.ne']
    rw [hprod, Real.sqrt_sq (div_nonneg (mul_nonneg ha hb) hS.le)]
  simp_rw [hterm, div_eq_mul_inv]
  rw [← Finset.sum_mul, ← div_eq_mul_inv,
    Fin.sum_univ_eq_sum_range (fun k => (triAmp M (k + 1) : ℝ) * (triAmp M k : ℝ))]
  -- Key discrete gradient identity: `(ψ_M(k+1) - ψ_M(k))^2 = 1` for every `k < 2 * M`.
  have hstep_sq : ∀ k ∈ Finset.range (2 * M),
      ((triAmp M (k + 1) : ℝ) - (triAmp M k : ℝ)) ^ 2 = 1 := by
    intro k hk
    have hlt : k < 2 * M := Finset.mem_range.mp hk
    unfold triAmp
    by_cases hkm : k < M
    · have h1 : min (k + 1) (2 * M - (k + 1)) = k + 1 := min_eq_left (by omega)
      have h2 : min k (2 * M - k) = k := min_eq_left (by omega)
      rw [h1, h2]; push_cast; ring
    · have h1 : min (k + 1) (2 * M - (k + 1)) = 2 * M - (k + 1) := min_eq_right (by omega)
      have h2 : min k (2 * M - k) = 2 * M - k := min_eq_right (by omega)
      rw [h1, h2]
      have hle1 : k + 1 ≤ 2 * M := by omega
      have hle2 : k ≤ 2 * M := by omega
      rw [Nat.cast_sub hle1, Nat.cast_sub hle2]
      push_cast; ring
  have hsum_diff : ∑ k ∈ Finset.range (2 * M),
      ((triAmp M (k + 1) : ℝ) - (triAmp M k : ℝ)) ^ 2 = 2 * (M : ℝ) := by
    rw [Finset.sum_congr rfl hstep_sq, Finset.sum_const, Finset.card_range]
    simp
  have hshift : ∑ k ∈ Finset.range (2 * M), (triAmp M (k + 1) : ℝ) ^ 2 = triNorm M := by
    have h1 := Finset.sum_range_succ (fun k => (triAmp M k : ℝ) ^ 2) (2 * M)
    have h2 := Finset.sum_range_succ' (fun k => (triAmp M k : ℝ) ^ 2) (2 * M)
    have hz0 : triAmp M 0 = 0 := by simp [triAmp]
    have hz2 : triAmp M (2 * M) = 0 := by simp [triAmp]
    rw [hz0] at h2; rw [hz2] at h1
    simp only [Nat.cast_zero, zero_pow (by norm_num : 2 ≠ 0), add_zero] at h1 h2
    linarith [sum_triAmp_sq_real M]
  have hexp : ∑ k ∈ Finset.range (2 * M), ((triAmp M (k + 1) : ℝ) - (triAmp M k : ℝ)) ^ 2 =
      (∑ k ∈ Finset.range (2 * M), (triAmp M (k + 1) : ℝ) ^ 2) +
      (∑ k ∈ Finset.range (2 * M), (triAmp M k : ℝ) ^ 2) -
      2 * ∑ k ∈ Finset.range (2 * M), (triAmp M (k + 1) : ℝ) * (triAmp M k : ℝ) := by
    have hpt : ∀ k : ℕ, ((triAmp M (k + 1) : ℝ) - (triAmp M k : ℝ)) ^ 2 =
        ((triAmp M (k + 1) : ℝ) ^ 2 + (triAmp M k : ℝ) ^ 2) -
        2 * ((triAmp M (k + 1) : ℝ) * (triAmp M k : ℝ)) := fun _ => by ring
    simp_rw [hpt, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hcross : ∑ k ∈ Finset.range (2 * M), (triAmp M (k + 1) : ℝ) * (triAmp M k : ℝ) =
      triNorm M - (M : ℝ) := by
    linarith [sum_triAmp_sq_real M]
  rw [hcross]
  unfold triNorm
  have hMpos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  have hden : (0 : ℝ) < 2 * (M : ℝ) ^ 2 + 1 := by positivity
  push_cast
  field_simp [hMpos.ne', hden.ne']

/-- Choosing `M_n = 2 * (Nat.sqrt n + 1)` ensures `(tri_bhattacharyya)^ (2 * n) ≥ 1 / 4` for all `n ≥ 1`. -/
def triGridSize (n : ℕ) : ℕ := 2 * (Nat.sqrt n + 1)

lemma triGridSize_ge_two (n : ℕ) : 2 ≤ triGridSize n := by
  unfold triGridSize; omega

lemma triGridSize_ge_one (n : ℕ) : 1 ≤ triGridSize n :=
  le_trans (by norm_num) (triGridSize_ge_two n)

lemma four_mul_lt_triGridSize_sq (n : ℕ) : 4 * n < (triGridSize n) ^ 2 := by
  unfold triGridSize
  have h := Nat.lt_succ_sqrt n
  nlinarith

lemma tri_bhattacharyya_pow_ge_quarter {n : ℕ} (hn : 1 ≤ n) :
    (1 / 4 : ℝ) ≤ (∑ k : Fin (2 * triGridSize n),
      Real.sqrt (triWeight₀ (triGridSize n) k * triWeight₁ (triGridSize n) k)) ^ (2 * n) := by
  set M := triGridSize n
  have hM1 : 1 ≤ M := triGridSize_ge_one n
  rw [tri_bhattacharyya_exact hM1]
  have hlt : 4 * n < M ^ 2 := four_mul_lt_triGridSize_sq n
  have hden : (8 * (n : ℝ)) ≤ 2 * (M : ℝ) ^ 2 + 1 := by
    have : (4 * n : ℝ) < (M : ℝ) ^ 2 := by exact_mod_cast hlt
    linarith
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hx_le : 3 / (2 * (M : ℝ) ^ 2 + 1) ≤ 3 / (8 * (n : ℝ)) :=
    div_le_div_of_nonneg_left (by norm_num) (by positivity) hden
  have hbase_le : 1 - 3 / (8 * (n : ℝ)) ≤ 1 - 3 / (2 * (M : ℝ) ^ 2 + 1) := by linarith
  have hbase_nonneg : 0 ≤ 1 - 3 / (8 * (n : ℝ)) := by
    have h1 : (1 : ℝ) ≤ (n : ℝ) := Nat.one_le_cast.mpr hn
    have h2 : 3 / (8 * (n : ℝ)) ≤ 3 / 8 :=
      div_le_div_of_nonneg_left (by norm_num) (by norm_num) (by linarith)
    linarith
  have hbern := one_sub_mul_le_pow (x := 3 / (8 * (n : ℝ))) (by linarith) (2 * n)
  have hcalc : 1 - ((2 * n : ℕ) : ℝ) * (3 / (8 * (n : ℝ))) = 1 / 4 := by
    push_cast
    field_simp [hn_pos.ne']
    ring
  rw [hcalc] at hbern
  exact le_trans hbern (pow_le_pow_left₀ hbase_nonneg hbase_le (2 * n))

/-- Normalized geometric scale random variable `W(k) = c(M, r) * r^k` on `Fin (2 * M)`,
normalized so that `∑ k, triWeight₀ M k * W(k) = 1`. -/
noncomputable def triScaleNorm (M : ℕ) (r : ℝ) : ℝ :=
  ∑ k : Fin (2 * M), triWeight₀ M k * r ^ k.1

noncomputable def triScale (M : ℕ) (r : ℝ) (k : Fin (2 * M)) : ℝ :=
  r ^ k.1 / triScaleNorm M r

lemma triScaleNorm_ge_one {M : ℕ} (hM : 1 ≤ M) {r : ℝ} (hr : 1 ≤ r) :
    1 ≤ triScaleNorm M r := by
  unfold triScaleNorm
  calc (1 : ℝ) = ∑ k : Fin (2 * M), triWeight₀ M k * 1 := by
        simp [sum_triWeight₀_eq_one hM]
    _ ≤ ∑ k : Fin (2 * M), triWeight₀ M k * r ^ k.1 :=
        Finset.sum_le_sum fun k _ =>
          mul_le_mul_of_nonneg_left (one_le_pow₀ hr) (triWeight₀_nonneg hM k)

lemma triScaleNorm_le_pow {M : ℕ} (hM : 1 ≤ M) {r : ℝ} (hr : 1 ≤ r) :
    triScaleNorm M r ≤ r ^ (2 * M) := by
  unfold triScaleNorm
  calc ∑ k : Fin (2 * M), triWeight₀ M k * r ^ k.1
      ≤ ∑ k : Fin (2 * M), triWeight₀ M k * r ^ (2 * M) :=
        Finset.sum_le_sum fun k _ =>
          mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hr k.2.le) (triWeight₀_nonneg hM k)
    _ = r ^ (2 * M) := by
        rw [← Finset.sum_mul, sum_triWeight₀_eq_one hM, one_mul]

lemma triScale_pos {M : ℕ} (hM : 1 ≤ M) {r : ℝ} (hr : 1 ≤ r) (k : Fin (2 * M)) :
    0 < triScale M r k :=
  div_pos (pow_pos (by linarith) k.1) (lt_of_lt_of_le zero_lt_one (triScaleNorm_ge_one hM hr))

lemma triScale_le_pow {M : ℕ} (hM : 1 ≤ M) {r : ℝ} (hr : 1 ≤ r) (k : Fin (2 * M)) :
    triScale M r k ≤ r ^ (2 * M) := by
  unfold triScale
  have hnorm : 1 ≤ triScaleNorm M r := triScaleNorm_ge_one hM hr
  calc r ^ k.1 / triScaleNorm M r
      ≤ r ^ k.1 / 1 := div_le_div_of_nonneg_left (pow_nonneg (by linarith) _) zero_lt_one hnorm
    _ = r ^ k.1 := div_one _
    _ ≤ r ^ (2 * M) := pow_le_pow_right₀ hr k.2.le

lemma expect_triScale_eq_one {M : ℕ} (hM : 1 ≤ M) {r : ℝ} (hr : 1 ≤ r) :
    finExpect (triWeight₀ M) (triScale M r) = 1 := by
  unfold finExpect triScale
  have hpos : 0 < triScaleNorm M r := lt_of_lt_of_le zero_lt_one (triScaleNorm_ge_one hM hr)
  simp_rw [mul_div_assoc', div_eq_mul_inv]
  rw [← Finset.sum_mul, ← div_eq_mul_inv]
  exact div_self hpos.ne'

/-- Exact multiplicative shift law: `r * triScale M r k = r^(k + 1) / triScaleNorm M r`. -/
lemma mul_triScale_eq {M : ℕ} (r : ℝ) (k : Fin (2 * M)) :
    r * triScale M r k = r ^ (k.1 + 1) / triScaleNorm M r := by
  unfold triScale
  rw [pow_succ, mul_div_assoc', mul_comm r (r ^ k.1)]

/-- `n`-fold product shift coupling between `∏ i, triWeight₀ M (ks i)` and `∏ i, triWeight₁ M (ks i)`. -/
lemma sum_pi_triWeight₀_shift {n M : ℕ} (F : (Fin n → ℕ) → ℝ) :
    ∑ ks : Fin n → Fin (2 * M), (∏ i, triWeight₀ M (ks i)) * F (fun i => (ks i).1 + 1) =
    ∑ ks : Fin n → Fin (2 * M), (∏ i, triWeight₁ M (ks i)) * F (fun i => (ks i).1) := by
  induction n with
  | zero =>
      simp only [Finset.univ_unique, Finset.sum_singleton, Fin.prod_univ_zero, one_mul]
      congr 1
      funext i
      exact Fin.elim0 i
  | succ n ih =>
      let e : Fin (2 * M) × (Fin n → Fin (2 * M)) ≃ (Fin (n + 1) → Fin (2 * M)) :=
        { toFun := fun p => Fin.cons p.1 p.2
          invFun := fun f => (f 0, fun j => f j.succ)
          left_inv := fun ⟨a, rest⟩ => by
            ext <;> simp
          right_inv := fun f => by
            funext i
            refine Fin.cases ?_ ?_ i <;> simp }
      rw [← Equiv.sum_comp e, ← Equiv.sum_comp e, Fintype.sum_prod_type, Fintype.sum_prod_type]
      have hlhs : ∀ a : Fin (2 * M), ∀ rest : Fin n → Fin (2 * M),
          (∏ i : Fin (n + 1), triWeight₀ M (e (a, rest) i)) *
            F (fun i => (e (a, rest) i).1 + 1) =
          triWeight₀ M a * ((∏ j : Fin n, triWeight₀ M (rest j)) *
            F (Fin.cons (a.1 + 1) (fun j => (rest j).1 + 1))) := by
        intro a rest
        rw [Fin.prod_univ_succ]
        have h0 : e (a, rest) 0 = a := rfl
        have hs : ∀ j : Fin n, e (a, rest) j.succ = rest j := fun j => by simp [e]
        have hfun : (fun i : Fin (n + 1) => (e (a, rest) i).1 + 1) =
            Fin.cons (a.1 + 1) (fun j => (rest j).1 + 1) := by
          funext i; refine Fin.cases ?_ ?_ i <;> simp [h0, hs]
        rw [h0, hfun]
        simp_rw [hs]
        ring
      have hrhs : ∀ a : Fin (2 * M), ∀ rest : Fin n → Fin (2 * M),
          (∏ i : Fin (n + 1), triWeight₁ M (e (a, rest) i)) *
            F (fun i => (e (a, rest) i).1) =
          triWeight₁ M a * ((∏ j : Fin n, triWeight₁ M (rest j)) *
            F (Fin.cons a.1 (fun j => (rest j).1))) := by
        intro a rest
        rw [Fin.prod_univ_succ]
        have h0 : e (a, rest) 0 = a := rfl
        have hs : ∀ j : Fin n, e (a, rest) j.succ = rest j := fun j => by simp [e]
        have hfun : (fun i : Fin (n + 1) => (e (a, rest) i).1) =
            Fin.cons a.1 (fun j => (rest j).1) := by
          funext i; refine Fin.cases ?_ ?_ i <;> simp [h0, hs]
        rw [h0, hfun]
        simp_rw [hs]
        ring
      simp_rw [hlhs, hrhs, ← Finset.mul_sum]
      have hinner : ∀ a : Fin (2 * M),
          ∑ rest : Fin n → Fin (2 * M), (∏ j, triWeight₀ M (rest j)) *
            F (Fin.cons (a.1 + 1) (fun j => (rest j).1 + 1)) =
          ∑ rest : Fin n → Fin (2 * M), (∏ j, triWeight₁ M (rest j)) *
            F (Fin.cons (a.1 + 1) (fun j => (rest j).1)) := fun a =>
        ih (fun v => F (Fin.cons (a.1 + 1) v))
      simp_rw [hinner]
      exact sum_triWeight₀_shift (fun m => ∑ rest : Fin n → Fin (2 * M),
        (∏ j, triWeight₁ M (rest j)) * F (Fin.cons m (fun j => (rest j).1)))

/-- Asymptotic scaling of the grid size: `((triGridSize n + 1 : ℝ)^2) / n → 4` as `n → ∞`. -/
lemma tendsto_triGridSize_succ_sq_div :
    Tendsto (fun n : ℕ => ((triGridSize n + 1 : ℝ) ^ 2) / (n : ℝ)) atTop (nhds 4) := by
  -- Squeeze: for `n ≥ 1`, `4 < ((2 (⌊√n⌋ + 1) + 1)^2) / n ≤ 4 + 12 / √n + 9 / n`.
  have hlo : ∀ᶠ n : ℕ in atTop, (4 : ℝ) ≤ ((triGridSize n + 1 : ℝ) ^ 2) / (n : ℝ) := by
    filter_upwards [eventually_ge_atTop 1] with n hn
    have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
    rw [le_div_iff₀ hn_pos]
    have hlt : 4 * n < (triGridSize n) ^ 2 := four_mul_lt_triGridSize_sq n
    have hlt_r : 4 * (n : ℝ) < (triGridSize n : ℝ) ^ 2 := by exact_mod_cast hlt
    have hge : (triGridSize n : ℝ) ≤ (triGridSize n : ℝ) + 1 := by linarith
    have hnn : (0 : ℝ) ≤ (triGridSize n : ℝ) := Nat.cast_nonneg _
    nlinarith
  have hhi : ∀ᶠ n : ℕ in atTop,
      ((triGridSize n + 1 : ℝ) ^ 2) / (n : ℝ) ≤ 4 + 12 / Real.sqrt (n : ℝ) + 9 / (n : ℝ) := by
    filter_upwards [eventually_ge_atTop 1] with n hn
    have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
    have hsqrt_le : (Nat.sqrt n : ℝ) ≤ Real.sqrt (n : ℝ) := by
      have h1 : (Nat.sqrt n) ^ 2 ≤ n := by
        simpa [sq] using Nat.sqrt_le n
      have h1r : (Nat.sqrt n : ℝ) ^ 2 ≤ (n : ℝ) := by exact_mod_cast h1
      rw [← Real.sqrt_sq (Nat.cast_nonneg (Nat.sqrt n))]
      exact Real.sqrt_le_sqrt h1r
    have hM_le : (triGridSize n : ℝ) + 1 ≤ 2 * Real.sqrt (n : ℝ) + 3 := by
      unfold triGridSize
      push_cast
      linarith
    have hsq_le : ((triGridSize n : ℝ) + 1) ^ 2 ≤ (2 * Real.sqrt (n : ℝ) + 3) ^ 2 := by
      have hnn : 0 ≤ (triGridSize n : ℝ) + 1 := by positivity
      nlinarith
    have hexp : (2 * Real.sqrt (n : ℝ) + 3) ^ 2 = 4 * (n : ℝ) + 12 * Real.sqrt (n : ℝ) + 9 := by
      have hsq : (Real.sqrt (n : ℝ)) ^ 2 = (n : ℝ) := Real.sq_sqrt hn_pos.le
      nlinarith
    rw [hexp] at hsq_le
    rw [div_le_iff₀ hn_pos]
    have hsqrt_pos : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.mpr hn_pos
    have hcalc : (4 + 12 / Real.sqrt (n : ℝ) + 9 / (n : ℝ)) * (n : ℝ) =
        4 * (n : ℝ) + 12 * Real.sqrt (n : ℝ) + 9 := by
      have hsq : Real.sqrt (n : ℝ) * Real.sqrt (n : ℝ) = (n : ℝ) := Real.mul_self_sqrt hn_pos.le
      field_simp [hn_pos.ne', hsqrt_pos.ne']
      nlinarith
    linarith
  have hlim_hi : Tendsto (fun n : ℕ => (4 : ℝ) + 12 / Real.sqrt (n : ℝ) + 9 / (n : ℝ))
      atTop (nhds 4) := by
    have h1 : Tendsto (fun n : ℕ => (n : ℝ)⁻¹) atTop (nhds 0) :=
      tendsto_inv_atTop_zero.comp tendsto_natCast_atTop_atTop
    have h2 : Tendsto (fun n : ℕ => (Real.sqrt (n : ℝ))⁻¹) atTop (nhds 0) := by
      have hsq : Tendsto (fun n : ℕ => Real.sqrt (n : ℝ)) atTop atTop :=
        Filter.tendsto_atTop.mpr fun b => by
          obtain ⟨K, hK⟩ := exists_nat_gt (max b 0)
          filter_upwards [eventually_ge_atTop (K ^ 2)] with n hn
          have h1 : (K : ℝ) ^ 2 ≤ (n : ℝ) := by exact_mod_cast hn
          have h2 : (K : ℝ) ≤ Real.sqrt (n : ℝ) := by
            rw [← Real.sqrt_sq (Nat.cast_nonneg K)]
            exact Real.sqrt_le_sqrt h1
          exact le_trans (le_trans (le_max_left b 0) hK.le) h2
      exact tendsto_inv_atTop_zero.comp hsq
    have h3 : Tendsto (fun n : ℕ => (4 : ℝ) + 12 * (Real.sqrt (n : ℝ))⁻¹ + 9 * (n : ℝ)⁻¹)
        atTop (nhds (4 + 12 * 0 + 9 * 0)) :=
      (tendsto_const_nhds.add (tendsto_const_nhds.mul h2)).add (tendsto_const_nhds.mul h1)
    simpa [div_eq_mul_inv] using h3
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim_hi hlo hhi

/-- Rademacher sign valuation `Bool → {±1}`. -/
def signVal (b : Bool) : ℝ := if b then 1 else -1

lemma signVal_sq (b : Bool) : (signVal b) ^ 2 = 1 := by
  cases b <;> norm_num [signVal]

lemma abs_signVal (b : Bool) : |signVal b| = 1 := by
  cases b <;> norm_num [signVal]

lemma sum_rademacher_prob : ∑ _b : Bool, (2 : ℝ)⁻¹ = 1 := by
  norm_num

lemma sum_rademacher_signVal : ∑ b : Bool, (2 : ℝ)⁻¹ * signVal b = 0 := by
  simp [signVal]

lemma sum_rademacher_signVal_sq : ∑ b : Bool, (2 : ℝ)⁻¹ * (signVal b) ^ 2 = 1 := by
  simp [signVal]

/-! ### Section 4: Verbatim Problem Formalization (`NoiseModel`, `frobRisk`, Benchmarks, `UniformRiskDominates`) -/

/-- Exact finite-probability noise model `(Z_{i,n})` satisfying every verbatim requirement of the
upstream problem statement:
  - independent random vectors `Z_{1,n}, ..., Z_{n,n} ∈ ℝ^{p_n}` (`indep_Z`),
  - zero mean `E[(Z_{i,n})_j] = 0` (`mean_zero`),
  - identity covariance `E[Z_{i,n} Z_{i,n}ᵀ] = I_{p_n}` (`cov_eq_id`),
  - uniformly bounded `(4 + δ)`-th moments (`moment_bound`, with `δ = 2`, i.e., `6`-th moment). -/
structure NoiseModel (p : ℕ → ℕ) where
  Ω : ℕ → Type
  instFin : ∀ n, Fintype (Ω n)
  prob : ∀ n, Ω n → ℝ
  prob_nonneg : ∀ n ω, 0 ≤ prob n ω
  sum_prob : ∀ n, ∑ ω : Ω n, prob n ω = 1
  Z : ∀ n, Fin n → Ω n → (Fin (p n) → ℝ)
  indep_Z : ∀ n, FinMutuallyIndep (prob n) (Z n)
  mean_zero : ∀ n (i : Fin n) (j : Fin (p n)),
    finExpect (prob n) (fun ω => Z n i ω j) = 0
  cov_eq_id : ∀ n (i : Fin n) (j k : Fin (p n)),
    finExpect (prob n) (fun ω => Z n i ω j * Z n i ω k) = if j = k then 1 else 0
  moment_bound : ∃ C : ℝ, ∀ n (i : Fin n) (j : Fin (p n)),
    finExpect (prob n) (fun ω => |Z n i ω j| ^ 6) ≤ C

attribute [instance] NoiseModel.instFin

/-- Observed data vectors `X_{i,n} = Σ_n^{1/2} Z_{i,n}` for a positive-definite covariance `Sig`. -/
noncomputable def obs {p : ℕ → ℕ} (M : NoiseModel p) (n : ℕ)
    (Sig : Matrix (Fin (p n)) (Fin (p n)) ℝ) (hSig : IsPosDef Sig)
    (ω : M.Ω n) : Fin n → (Fin (p n) → ℝ) :=
  fun i => (posDefSqrt Sig hSig) *ᵥ (M.Z n i ω)

/-- Exact Frobenius risk `R_n(Est; Sig) = E_Sig[‖Est(X) - Sig⁻¹‖_F^2]`. -/
noncomputable def frobRisk {p : ℕ → ℕ} (M : NoiseModel p) (n : ℕ)
    (Sig : Matrix (Fin (p n)) (Fin (p n)) ℝ) (hSig : IsPosDef Sig)
    (Est : (Fin n → (Fin (p n) → ℝ)) → Matrix (Fin (p n)) (Fin (p n)) ℝ) : ℝ :=
  finExpect (M.prob n) (fun ω => frobSq (Est (obs M n Sig hSig ω) - Sig⁻¹))

lemma frobRisk_nonneg {p : ℕ → ℕ} (M : NoiseModel p) (n : ℕ)
    (Sig : Matrix (Fin (p n)) (Fin (p n)) ℝ) (hSig : IsPosDef Sig)
    (Est : (Fin n → (Fin (p n) → ℝ)) → Matrix (Fin (p n)) (Fin (p n)) ℝ) :
    0 ≤ frobRisk M n Sig hSig Est :=
  Finset.sum_nonneg fun ω _ => mul_nonneg (M.prob_nonneg n ω) (frobSq_nonneg _)

lemma frobRisk_congr_sig {p : ℕ → ℕ} (M : NoiseModel p) (n : ℕ)
    {Sig₁ Sig₂ : Matrix (Fin (p n)) (Fin (p n)) ℝ} (hEq : Sig₁ = Sig₂)
    (h₁ : IsPosDef Sig₁) (h₂ : IsPosDef Sig₂)
    (Est : (Fin n → (Fin (p n) → ℝ)) → Matrix (Fin (p n)) (Fin (p n)) ℝ) :
    frobRisk M n Sig₁ h₁ Est = frobRisk M n Sig₂ h₂ Est := by
  subst hEq; rfl

/-- Worst-case nonnegative excess Frobenius risk at sample size `n` in `ℝ≥0∞` (avoiding real `sSup`
truncation on unbounded sets):
`sup_{Σ ∈ 𝒞_{[m, M]}} sup_{b ∈ B} max(0, R_n(T_n(S_n†); Σ_n) - R_n(b; Σ_n))`. -/
noncomputable def worstCaseRegret {p : ℕ → ℕ} (M : NoiseModel p) (m M_hi : ℝ) (hm : 0 < m)
    (B : Type*)
    (bench : B → ∀ n, (Fin n → (Fin (p n) → ℝ)) → Matrix (Fin (p n)) (Fin (p n)) ℝ)
    (T : ∀ n, Matrix (Fin (p n)) (Fin (p n)) ℝ → Matrix (Fin (p n)) (Fin (p n)) ℝ)
    (n : ℕ) : ℝ≥0∞ :=
  ⨆ (Sig : { S : ∀ k, Matrix (Fin (p k)) (Fin (p k)) ℝ // InSpectralClass p m M_hi S }),
  ⨆ (b : B),
    ENNReal.ofReal
      (frobRisk M n (Sig.1 n) (inSpectralBounds_isPosDef hm (Sig.2 n))
         (fun X => T n (moorePenrose (sampleCov X))) -
       frobRisk M n (Sig.1 n) (inSpectralBounds_isPosDef hm (Sig.2 n)) (bench b n))

/-- Exact formalization of the SolveAll uniform risk dominance condition:
`limsup_{n → ∞} sup_{Σ ∈ 𝒞_{[m, M]}} sup_{b ∈ B} { R_n(T_n(S_n†); Σ_n) - R_n(b; Σ_n) } ≤ 0`. -/
def UniformRiskDominates {p : ℕ → ℕ} (M : NoiseModel p) (m M_hi : ℝ) (hm : 0 < m)
    (B : Type*)
    (bench : B → ∀ n, (Fin n → (Fin (p n) → ℝ)) → Matrix (Fin (p n)) (Fin (p n)) ℝ)
    (T : ∀ n, Matrix (Fin (p n)) (Fin (p n)) ℝ → Matrix (Fin (p n)) (Fin (p n)) ℝ) : Prop :=
  Filter.limsup (worstCaseRegret M m M_hi hm B bench T) Filter.atTop ≤ 0

/-- Exact `ε-N` equivalence certifying that `UniformRiskDominates` agrees identically with the
analytic definition of `limsup_{n → ∞} sup_{Σ ∈ 𝒞} sup_{b ∈ B} (R_n(T_n; Σ_n) - R_n(b; Σ_n)) ≤ 0`. -/
theorem uniformRiskDominates_iff_forall_eps {p : ℕ → ℕ} (M : NoiseModel p) (m M_hi : ℝ) (hm : 0 < m)
    (B : Type*)
    (bench : B → ∀ n, (Fin n → (Fin (p n) → ℝ)) → Matrix (Fin (p n)) (Fin (p n)) ℝ)
    (T : ∀ n, Matrix (Fin (p n)) (Fin (p n)) ℝ → Matrix (Fin (p n)) (Fin (p n)) ℝ) :
    UniformRiskDominates M m M_hi hm B bench T ↔
    ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N,
      ∀ (Sig : ∀ k, Matrix (Fin (p k)) (Fin (p k)) ℝ) (hSig : InSpectralClass p m M_hi Sig)
        (b : B),
        frobRisk M n (Sig n) (inSpectralBounds_isPosDef hm (hSig n))
          (fun X => T n (moorePenrose (sampleCov X))) -
        frobRisk M n (Sig n) (inSpectralBounds_isPosDef hm (hSig n)) (bench b n) ≤ ε := by
  constructor
  · intro hdom ε hε
    have hlt : Filter.limsup (worstCaseRegret M m M_hi hm B bench T) Filter.atTop < ENNReal.ofReal ε :=
      lt_of_le_of_lt hdom (ENNReal.ofReal_pos.mpr hε)
    have hev : ∀ᶠ n in Filter.atTop, worstCaseRegret M m M_hi hm B bench T n < ENNReal.ofReal ε :=
      Filter.eventually_lt_of_limsup_lt hlt
    rw [Filter.eventually_atTop] at hev
    obtain ⟨N, hN⟩ := hev
    refine ⟨N, fun n hn Sig hSig b => ?_⟩
    have hle1 : ENNReal.ofReal
        (frobRisk M n (Sig n) (inSpectralBounds_isPosDef hm (hSig n))
           (fun X => T n (moorePenrose (sampleCov X))) -
         frobRisk M n (Sig n) (inSpectralBounds_isPosDef hm (hSig n)) (bench b n)) ≤
        worstCaseRegret M m M_hi hm B bench T n := by
      unfold worstCaseRegret
      exact le_iSup_of_le ⟨Sig, hSig⟩ (le_iSup_of_le b le_rfl)
    have hle2 : ENNReal.ofReal
        (frobRisk M n (Sig n) (inSpectralBounds_isPosDef hm (hSig n))
           (fun X => T n (moorePenrose (sampleCov X))) -
         frobRisk M n (Sig n) (inSpectralBounds_isPosDef hm (hSig n)) (bench b n)) ≤
        ENNReal.ofReal ε := le_trans hle1 (hN n hn).le
    exact (ENNReal.ofReal_le_ofReal_iff hε.le).mp hle2
  · intro hall
    unfold UniformRiskDominates
    refine le_of_forall_pos_le_add fun δ hδ => ?_
    rw [zero_add]
    have hε_ex : ∃ ε : ℝ, 0 < ε ∧ ENNReal.ofReal ε ≤ δ := by
      by_cases htop : δ = ⊤
      · exact ⟨1, zero_lt_one, by simp [htop]⟩
      · refine ⟨δ.toReal, ENNReal.toReal_pos hδ.ne' htop, ?_⟩
        rw [ENNReal.ofReal_toReal htop]
    obtain ⟨ε, hε_pos, hε_le⟩ := hε_ex
    obtain ⟨N, hN⟩ := hall ε hε_pos
    have hev : ∀ᶠ n in Filter.atTop, worstCaseRegret M m M_hi hm B bench T n ≤ δ := by
      filter_upwards [Filter.eventually_ge_atTop N] with n hn
      unfold worstCaseRegret
      refine iSup_le fun ⟨Sig, hSig⟩ => iSup_le fun b => ?_
      exact le_trans (ENNReal.ofReal_le_ofReal (hN n hn Sig hSig b)) hε_le
    exact Filter.limsup_le_of_le (by isBoundedDefault) hev

/-- Helper: if `worstCaseRegret n ≥ ENNReal.ofReal (lb n)` eventually and `lb n → L > 0`,
then `ENNReal.ofReal L ≤ liminf (worstCaseRegret) ≤ limsup (worstCaseRegret)` and
`¬ UniformRiskDominates`. -/
lemma not_uniformRiskDominates_of_tendsto_lower_bound {p : ℕ → ℕ} (M : NoiseModel p)
    (m M_hi L : ℝ) (hm : 0 < m) (hL : 0 < L)
    (B : Type*)
    (bench : B → ∀ n, (Fin n → (Fin (p n) → ℝ)) → Matrix (Fin (p n)) (Fin (p n)) ℝ)
    (T : ∀ n, Matrix (Fin (p n)) (Fin (p n)) ℝ → Matrix (Fin (p n)) (Fin (p n)) ℝ)
    (lb : ℕ → ℝ) (hlb_lim : Tendsto lb atTop (nhds L))
    (hlb_le : ∀ᶠ n in atTop, ENNReal.ofReal (lb n) ≤ worstCaseRegret M m M_hi hm B bench T n) :
    ENNReal.ofReal L ≤ Filter.liminf (worstCaseRegret M m M_hi hm B bench T) atTop ∧
    ENNReal.ofReal L ≤ Filter.limsup (worstCaseRegret M m M_hi hm B bench T) atTop ∧
    ¬ UniformRiskDominates M m M_hi hm B bench T := by
  have hlim_enn : Tendsto (fun n => ENNReal.ofReal (lb n)) atTop (nhds (ENNReal.ofReal L)) :=
    ENNReal.continuous_ofReal.continuousAt.tendsto.comp hlb_lim
  have hliminf : ENNReal.ofReal L ≤ Filter.liminf (worstCaseRegret M m M_hi hm B bench T) atTop := by
    rw [← hlim_enn.liminf_eq]
    exact Filter.liminf_le_liminf hlb_le
  have hlimsup : ENNReal.ofReal L ≤ Filter.limsup (worstCaseRegret M m M_hi hm B bench T) atTop :=
    le_trans hliminf Filter.liminf_le_limsup
  refine ⟨hliminf, hlimsup, fun hdom => ?_⟩
  have hle0 : ENNReal.ofReal L ≤ 0 := le_trans hlimsup hdom
  exact not_lt_of_ge hle0 (ENNReal.ofReal_pos.mpr hL)

/-! #### Benchmark Classes (Verbatim Line 18 of Upstream Statement) -/

/-- Canonical linear-shrinkage benchmark class `ℬ_lin = { (α_n, β_n) ↦ α_n S_n† + β_n I }`. -/
def LinearShrinkageBench : Type := ∀ _n : ℕ, ℝ × ℝ

noncomputable def linearShrinkageEst (p : ℕ → ℕ) (b : LinearShrinkageBench) (n : ℕ)
    (X : Fin n → (Fin (p n) → ℝ)) : Matrix (Fin (p n)) (Fin (p n)) ℝ :=
  (b n).1 • moorePenrose (sampleCov X) + (b n).2 • (1 : Matrix (Fin (p n)) (Fin (p n)) ℝ)

/-- Strictly positive linear-shrinkage benchmark class `ℬ_lin⁺ = { (α_n, β_n) : α_n > 0 }`. -/
def PosLinearShrinkageBench : Type := ∀ _n : ℕ, { α : ℝ // 0 < α } × ℝ

noncomputable def posLinearShrinkageEst (p : ℕ → ℕ) (b : PosLinearShrinkageBench) (n : ℕ)
    (X : Fin n → (Fin (p n) → ℝ)) : Matrix (Fin (p n)) (Fin (p n)) ℝ :=
  (b n).1.1 • moorePenrose (sampleCov X) + (b n).2 • (1 : Matrix (Fin (p n)) (Fin (p n)) ℝ)

/-- Strictly positive scaled ridge benchmark class
`ℬ_ridge_scaled = { (α_n, λ_n) : α_n > 0, λ_n > 0 ↦ α_n (S_n + λ_n I)⁻¹ }`. -/
def ScaledRidgeBench : Type := ∀ _n : ℕ, { α : ℝ // 0 < α } × { lam : ℝ // 0 < lam }

noncomputable def scaledRidgeEst (p : ℕ → ℕ) (b : ScaledRidgeBench) (n : ℕ)
    (X : Fin n → (Fin (p n) → ℝ)) : Matrix (Fin (p n)) (Fin (p n)) ℝ :=
  (b n).1.1 • (sampleCov X + (b n).2.1 • (1 : Matrix (Fin (p n)) (Fin (p n)) ℝ))⁻¹

/-- Constant-estimator benchmark class `ℬ_const ⊆ ℬ_all` (all deterministic target sequences). -/
def ConstBench (p : ℕ → ℕ) : Type := ∀ n : ℕ, Matrix (Fin (p n)) (Fin (p n)) ℝ

def constEst (p : ℕ → ℕ) (b : ConstBench p) (n : ℕ)
    (_X : Fin n → (Fin (p n) → ℝ)) : Matrix (Fin (p n)) (Fin (p n)) ℝ :=
  b n

/-- Exact inverse of a positive scalar multiple of the identity: `(s • 1)⁻¹ = s⁻¹ • 1`. -/
lemma inv_smul_one {p : ℕ} {s : ℝ} (hs : s ≠ 0) :
    (s • (1 : Matrix (Fin p) (Fin p) ℝ))⁻¹ = s⁻¹ • (1 : Matrix (Fin p) (Fin p) ℝ) := by
  refine Matrix.inv_eq_right_inv ?_
  rw [smul_mul_smul_comm, mul_inv_cancel₀ hs, mul_one, one_smul]

/-- Exact inverse of a diagonal matrix with nonzero entries. -/
lemma inv_diagonal {p : ℕ} {d : Fin p → ℝ} (hd : ∀ i, d i ≠ 0) :
    (Matrix.diagonal d)⁻¹ = Matrix.diagonal (fun i => (d i)⁻¹) := by
  refine Matrix.inv_eq_right_inv ?_
  rw [Matrix.diagonal_mul_diagonal]
  ext i j
  by_cases hij : i = j
  · subst hij; simp [mul_inv_cancel₀ (hd i)]
  · simp [hij]

/-- For `ℬ_lin`, at any isotropic covariance `s • 1` (`s > 0`), choosing `(0, s⁻¹)` achieves
exact zero Frobenius risk. -/
lemma frobRisk_linearShrinkage_zero_at_isotropic {p : ℕ → ℕ} (M : NoiseModel p) (n : ℕ)
    {s : ℝ} (hs : 0 < s) (hS : IsPosDef (s • (1 : Matrix (Fin (p n)) (Fin (p n)) ℝ))) :
    frobRisk M n (s • 1) hS (linearShrinkageEst p (fun _ => (0, s⁻¹)) n) = 0 := by
  unfold frobRisk finExpect linearShrinkageEst
  simp [inv_smul_one hs.ne']

/-- For `ℬ_lin⁺` (strictly positive `α > 0`), at any isotropic `s • 1` (`s > 0`), the infimum
benchmark risk is `0` (for every `ε > 0`, some `α > 0` has risk `≤ ε`). -/
lemma exists_posLinearShrinkage_risk_le {p : ℕ → ℕ} (M : NoiseModel p) (n : ℕ)
    {s ε : ℝ} (hs : 0 < s) (hε : 0 < ε)
    (hS : IsPosDef (s • (1 : Matrix (Fin (p n)) (Fin (p n)) ℝ))) :
    ∃ b : PosLinearShrinkageBench,
      frobRisk M n (s • 1) hS (posLinearShrinkageEst p b n) ≤ ε := by
  set K : ℝ := finExpect (M.prob n)
    (fun ω => frobSq (moorePenrose (sampleCov (obs M n (s • 1) hS ω))))
  have hK_nonneg : 0 ≤ K :=
    Finset.sum_nonneg fun ω _ => mul_nonneg (M.prob_nonneg n ω) (frobSq_nonneg _)
  set α : ℝ := Real.sqrt (ε / (K + 1))
  have hα_pos : 0 < α := Real.sqrt_pos.mpr (div_pos hε (by linarith))
  refine ⟨fun _ => (⟨α, hα_pos⟩, s⁻¹), ?_⟩
  have hrisk : frobRisk M n (s • 1) hS (posLinearShrinkageEst p (fun _ => (⟨α, hα_pos⟩, s⁻¹)) n) =
      α ^ 2 * K := by
    dsimp only [K]
    unfold frobRisk finExpect posLinearShrinkageEst
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun ω _ => ?_
    dsimp only
    rw [inv_smul_one hs.ne', add_sub_cancel_right, frobSq_smul]
    ring
  rw [hrisk]
  have hα2 : α ^ 2 = ε / (K + 1) := Real.sq_sqrt (div_nonneg hε.le (by linarith))
  rw [hα2]
  have hKp : 0 < K + 1 := by linarith
  rw [div_mul_eq_mul_div, div_le_iff₀ hKp]
  nlinarith

/-- For `ℬ_ridge_scaled` (strictly positive `α, λ > 0`), at any isotropic `s • 1` (`s > 0`),
taking `α = λ / s` drives Frobenius risk to `0` as `λ → ∞`. -/
lemma exists_scaledRidge_risk_le {p : ℕ → ℕ} (M : NoiseModel p) (n : ℕ)
    {s ε : ℝ} (hs : 0 < s) (hε : 0 < ε)
    (hS : IsPosDef (s • (1 : Matrix (Fin (p n)) (Fin (p n)) ℝ))) :
    ∃ b : ScaledRidgeBench,
      frobRisk M n (s • 1) hS (scaledRidgeEst p b n) ≤ ε := by
  -- First establish the pointwise bound for any PSD matrix `A` and `lam > 0`:
  -- `frobSq ((lam / s) • (A + lam • 1)⁻¹ - s⁻¹ • 1) ≤ s⁻² * (p n) * lam⁻² * frobSq A`.
  have hpt : ∀ (A : Matrix (Fin (p n)) (Fin (p n)) ℝ) (hA : IsPosSemidef A)
      (lam : ℝ) (hlam : 0 < lam),
      frobSq ((lam / s) • (A + lam • (1 : Matrix (Fin (p n)) (Fin (p n)) ℝ))⁻¹ - s⁻¹ • 1) ≤
      s⁻¹ ^ 2 * (p n : ℝ) * lam⁻¹ ^ 2 * frobSq A := by
    intro A hA lam hlam
    set Mlam : Matrix (Fin (p n)) (Fin (p n)) ℝ := A + lam • 1
    have hMlam_pd : IsPosDef Mlam := hA.add_isPosDef (isPosDef_smul_one hlam)
    have hMlam_mul_inv : Mlam * Mlam⁻¹ = 1 := Matrix.mul_nonsing_inv Mlam hMlam_pd.isUnit_det
    have hdiff : (lam / s) • Mlam⁻¹ - s⁻¹ • 1 = (-s⁻¹) • (A * Mlam⁻¹) := by
      have h1 : lam • Mlam⁻¹ - 1 = -(A * Mlam⁻¹) := by
        have hsum : A * Mlam⁻¹ + lam • Mlam⁻¹ = 1 := by
          calc A * Mlam⁻¹ + lam • Mlam⁻¹
              = A * Mlam⁻¹ + (lam • (1 : Matrix (Fin (p n)) (Fin (p n)) ℝ)) * Mlam⁻¹ := by
                  rw [Matrix.smul_mul, Matrix.one_mul]
            _ = (A + lam • 1) * Mlam⁻¹ := (Matrix.add_mul _ _ _).symm
            _ = 1 := hMlam_mul_inv
        rw [← hsum]
        abel
      calc (lam / s) • Mlam⁻¹ - s⁻¹ • 1
          = s⁻¹ • (lam • Mlam⁻¹ - 1) := by
              rw [smul_sub, smul_smul, div_eq_inv_mul, mul_comm s⁻¹ lam]
        _ = s⁻¹ • (-(A * Mlam⁻¹)) := by rw [h1]
        _ = (-s⁻¹) • (A * Mlam⁻¹) := by rw [smul_neg, neg_smul]
    rw [hdiff, frobSq_smul, neg_sq]
    -- Bound `frobSq (A * Mlam⁻¹) ≤ p n * lam⁻² * frobSq A` column by column.
    have hfrob_le : frobSq (A * Mlam⁻¹) ≤ (p n : ℝ) * lam⁻¹ ^ 2 * frobSq A := by
      -- For every vector `v`, `vecNorm (Mlam⁻¹ *ᵥ v) ≤ lam⁻¹ * vecNorm v`.
      have hinv_norm : ∀ v : Fin (p n) → ℝ, vecNorm (Mlam⁻¹ *ᵥ v) ≤ lam⁻¹ * vecNorm v := by
        intro v
        set z := Mlam⁻¹ *ᵥ v
        have hMz : Mlam *ᵥ z = v := by
          simp only [z, Matrix.mulVec_mulVec, hMlam_mul_inv, Matrix.one_mulVec]
        have hAz : 0 ≤ dotProduct z (A *ᵥ z) := hA.2 z
        have hiden : dotProduct z (A *ᵥ z) + lam * vecSq z = dotProduct z v := by
          calc dotProduct z (A *ᵥ z) + lam * vecSq z
              = dotProduct z (Mlam *ᵥ z) := by
                  simp only [Mlam, Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec,
                    dotProduct_add, dotProduct_smul, smul_eq_mul, vecSq]
            _ = dotProduct z v := by rw [hMz]
        have hle : lam * vecSq z ≤ vecNorm z * vecNorm v := by
          have h1 : lam * vecSq z ≤ dotProduct z v := by linarith
          exact le_trans h1 (le_trans (le_abs_self _) (abs_dotProduct_le_vecNorm_mul z v))
        rw [← vecNorm_sq z] at hle
        have h1 : lam * vecNorm z ≤ vecNorm v := by nlinarith [vecNorm_nonneg z, vecNorm_nonneg v]
        calc vecNorm z = lam⁻¹ * (lam * vecNorm z) := by field_simp [hlam.ne']
          _ ≤ lam⁻¹ * vecNorm v := mul_le_mul_of_nonneg_left h1 (inv_nonneg.mpr hlam.le)
      -- For each column `j`, `vecSq (A *ᵥ (Mlam⁻¹ *ᵥ e_j)) ≤ frobSq A * lam⁻²`.
      have hcol_le : ∀ j : Fin (p n),
          ∑ i : Fin (p n), ((A * Mlam⁻¹) i j) ^ 2 ≤ lam⁻¹ ^ 2 * frobSq A := by
        intro j
        set z := Mlam⁻¹ *ᵥ Pi.single j (1 : ℝ)
        have hcol_eq : ∀ i : Fin (p n), (A * Mlam⁻¹) i j = dotProduct (A i) z := fun i => by
          have h1 : ((A * Mlam⁻¹) *ᵥ Pi.single j (1 : ℝ)) i = (A * Mlam⁻¹) i j := by simp
          rw [← h1, ← Matrix.mulVec_mulVec]
          rfl
        have hz_norm : vecNorm z ≤ lam⁻¹ := by
          have h1 := hinv_norm (Pi.single j (1 : ℝ))
          rw [vecNorm_single, mul_one] at h1
          exact h1
        have hz_sq : vecSq z ≤ lam⁻¹ ^ 2 := by
          rw [← vecNorm_sq z]
          nlinarith [vecNorm_nonneg z, inv_nonneg.mpr hlam.le]
        calc ∑ i : Fin (p n), ((A * Mlam⁻¹) i j) ^ 2
            = ∑ i : Fin (p n), (dotProduct (A i) z) ^ 2 :=
                Finset.sum_congr rfl fun i _ => by rw [hcol_eq i]
          _ ≤ ∑ i : Fin (p n), vecSq (A i) * vecSq z :=
                Finset.sum_le_sum fun i _ => dotProduct_sq_le_vecSq_mul (A i) z
          _ = frobSq A * vecSq z := by
                rw [← Finset.sum_mul]
                congr 1
                unfold frobSq vecSq dotProduct
                refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => by ring
          _ ≤ frobSq A * lam⁻¹ ^ 2 := mul_le_mul_of_nonneg_left hz_sq (frobSq_nonneg A)
          _ = lam⁻¹ ^ 2 * frobSq A := mul_comm _ _
      unfold frobSq
      rw [Finset.sum_comm]
      calc ∑ j : Fin (p n), ∑ i : Fin (p n), ((A * Mlam⁻¹) i j) ^ 2
          ≤ ∑ _j : Fin (p n), (lam⁻¹ ^ 2 * frobSq A) := Finset.sum_le_sum fun j _ => hcol_le j
        _ = (p n : ℝ) * lam⁻¹ ^ 2 * frobSq A := by simp [mul_assoc]
    calc s⁻¹ ^ 2 * frobSq (A * Mlam⁻¹)
        ≤ s⁻¹ ^ 2 * ((p n : ℝ) * lam⁻¹ ^ 2 * frobSq A) :=
          mul_le_mul_of_nonneg_left hfrob_le (sq_nonneg _)
      _ = s⁻¹ ^ 2 * (p n : ℝ) * lam⁻¹ ^ 2 * frobSq A := by ring
  set K : ℝ := finExpect (M.prob n) (fun ω => frobSq (sampleCov (obs M n (s • 1) hS ω)))
  have hK_nonneg : 0 ≤ K :=
    Finset.sum_nonneg fun ω _ => mul_nonneg (M.prob_nonneg n ω) (frobSq_nonneg _)
  set C : ℝ := s⁻¹ ^ 2 * (p n : ℝ) * K
  have hC_nonneg : 0 ≤ C := by positivity
  set lam : ℝ := Real.sqrt ((C + 1) / ε)
  have hlam_pos : 0 < lam := Real.sqrt_pos.mpr (div_pos (by linarith) hε)
  refine ⟨fun _ => (⟨lam / s, div_pos hlam_pos hs⟩, ⟨lam, hlam_pos⟩), ?_⟩
  have hrisk_le : frobRisk M n (s • 1) hS
      (scaledRidgeEst p (fun _ => (⟨lam / s, div_pos hlam_pos hs⟩, ⟨lam, hlam_pos⟩)) n) ≤
      lam⁻¹ ^ 2 * C := by
    unfold frobRisk finExpect scaledRidgeEst
    calc ∑ ω : M.Ω n, M.prob n ω *
            frobSq ((lam / s) • (sampleCov (obs M n (s • 1) hS ω) + lam • 1)⁻¹ - (s • 1)⁻¹)
        ≤ ∑ ω : M.Ω n, M.prob n ω *
            (s⁻¹ ^ 2 * (p n : ℝ) * lam⁻¹ ^ 2 * frobSq (sampleCov (obs M n (s • 1) hS ω))) := by
          refine Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left ?_ (M.prob_nonneg n ω)
          rw [inv_smul_one hs.ne']
          exact hpt _ (sampleCov_isPosSemidef _) lam hlam_pos
      _ = lam⁻¹ ^ 2 * C := by
          dsimp only [C, K]
          unfold finExpect
          rw [Finset.mul_sum, Finset.mul_sum]
          refine Finset.sum_congr rfl fun ω _ => by ring
  have hlam2 : lam ^ 2 = (C + 1) / ε := Real.sq_sqrt (div_nonneg (by linarith) hε.le)
  have hinv2 : lam⁻¹ ^ 2 = ε / (C + 1) := by
    rw [inv_pow, hlam2, inv_div]
  have hbound : lam⁻¹ ^ 2 * C ≤ ε := by
    rw [hinv2, div_mul_eq_mul_div, div_le_iff₀ (by linarith : 0 < C + 1)]
    nlinarith
  exact le_trans hrisk_le hbound

/-- For `ℬ_const`, any covariance `Sig` achieves exact zero benchmark risk via `b n = Sig⁻¹`. -/
lemma frobRisk_const_zero {p : ℕ → ℕ} (M : NoiseModel p) (n : ℕ)
    (Sig : Matrix (Fin (p n)) (Fin (p n)) ℝ) (hSig : IsPosDef Sig) :
    frobRisk M n Sig hSig (constEst p (fun k => if h : k = n then h ▸ Sig⁻¹ else 0) n) = 0 := by
  unfold frobRisk finExpect constEst
  simp

/-! ### Section 5: Route A — Verbatim Elliptical Witness and Disproof against `ℬ_lin`, `ℬ_lin⁺`, and `ℬ_ridge_scaled` -/

/-- Uniform Rademacher probability weight on `Fin p → Bool`. -/
noncomputable def rademacherVecProb (p : ℕ) (_g : Fin p → Bool) : ℝ :=
  (2 : ℝ)⁻¹ ^ p

lemma rademacherVecProb_eq_prod (p : ℕ) (g : Fin p → Bool) :
    rademacherVecProb p g = ∏ _j : Fin p, (2 : ℝ)⁻¹ := by
  simp [rademacherVecProb]

lemma sum_rademacherVecProb (p : ℕ) :
    ∑ g : Fin p → Bool, rademacherVecProb p g = 1 := by
  simp_rw [rademacherVecProb_eq_prod]
  exact sum_prod_weights_eq_one (fun (_ : Fin p) (_ : Bool) => (2 : ℝ)⁻¹)
    (fun _ => sum_rademacher_prob)

lemma expect_rademacherVec_coord (p : ℕ) (j : Fin p) :
    finExpect (rademacherVecProb p) (fun g => signVal (g j)) = 0 := by
  have h1 : finExpect (rademacherVecProb p) (fun g => signVal (g j)) =
      finExpect (fun g : Fin p → Bool => ∏ _ : Fin p, (2 : ℝ)⁻¹) (fun g => signVal (g j)) := by
    unfold finExpect
    refine Finset.sum_congr rfl fun g _ => by rw [rademacherVecProb_eq_prod]
  rw [h1, finExpect_pi_coord (fun _ _ => (2 : ℝ)⁻¹) (fun _ => sum_rademacher_prob) j signVal]
  exact sum_rademacher_signVal

lemma expect_rademacherVec_mul (p : ℕ) (j k : Fin p) :
    finExpect (rademacherVecProb p) (fun g => signVal (g j) * signVal (g k)) =
    if j = k then 1 else 0 := by
  by_cases hjk : j = k
  · subst hjk
    simp only [↓reduceIte]
    unfold finExpect
    have hsq : ∀ g : Fin p → Bool, signVal (g j) * signVal (g j) = 1 := fun g => by
      rw [← sq, signVal_sq]
    simp_rw [hsq, mul_one]
    exact sum_rademacherVecProb p
  · simp only [hjk, ↓reduceIte]
    have h1 : finExpect (rademacherVecProb p) (fun g => signVal (g j) * signVal (g k)) =
        finExpect (fun g : Fin p → Bool => ∏ _ : Fin p, (2 : ℝ)⁻¹)
          (fun g => signVal (g j) * signVal (g k)) := by
      unfold finExpect
      refine Finset.sum_congr rfl fun g _ => by rw [rademacherVecProb_eq_prod]
    rw [h1, finExpect_pi_mul_distinct (fun _ _ => (2 : ℝ)⁻¹) (fun _ => sum_rademacher_prob)
      hjk signVal signVal]
    unfold finExpect
    rw [sum_rademacher_signVal, zero_mul]

/-- Step ratio `r_n = 1 + 1 / M_n` for the triangular grid of size `M_n = triGridSize n`. -/
noncomputable def ellRatio (n : ℕ) : ℝ :=
  1 + (triGridSize n : ℝ)⁻¹

lemma one_lt_ellRatio (n : ℕ) : 1 < ellRatio n := by
  unfold ellRatio
  have hM : (0 : ℝ) < (triGridSize n : ℝ) := Nat.cast_pos.mpr (triGridSize_ge_one n)
  linarith [inv_pos.mpr hM]

lemma ellRatio_pow_le_nine (n : ℕ) :
    (ellRatio n) ^ (2 * triGridSize n) ≤ 9 := by
  set M := triGridSize n
  have hM1 : 1 ≤ M := triGridSize_ge_one n
  have h3 : (1 + (M : ℝ)⁻¹) ^ M ≤ 3 := one_add_inv_pow_le_three hM1
  have hnn : 0 ≤ (1 + (M : ℝ)⁻¹) ^ M := by positivity
  calc (ellRatio n) ^ (2 * M)
      = ((1 + (M : ℝ)⁻¹) ^ M) ^ 2 := by unfold ellRatio; rw [mul_comm, pow_mul]
    _ ≤ 3 ^ 2 := by nlinarith
    _ = 9 := by norm_num

/-- Factor probability weight for a single elliptical observation `(k, g)`. -/
noncomputable def ellFactorProb (p : ℕ → ℕ) (n : ℕ)
    (x : Fin (2 * triGridSize n) × (Fin (p n) → Bool)) : ℝ :=
  triWeight₀ (triGridSize n) x.1 * rademacherVecProb (p n) x.2

lemma ellFactorProb_nonneg (p : ℕ → ℕ) (n : ℕ)
    (x : Fin (2 * triGridSize n) × (Fin (p n) → Bool)) :
    0 ≤ ellFactorProb p n x :=
  mul_nonneg (triWeight₀_nonneg (triGridSize_ge_one n) x.1) (by unfold rademacherVecProb; positivity)

lemma sum_ellFactorProb (p : ℕ → ℕ) (n : ℕ) :
    ∑ x : Fin (2 * triGridSize n) × (Fin (p n) → Bool), ellFactorProb p n x = 1 := by
  rw [Fintype.sum_prod_type]
  unfold ellFactorProb
  simp_rw [← Finset.mul_sum, sum_rademacherVecProb, mul_one]
  exact sum_triWeight₀_eq_one (triGridSize_ge_one n)

/-- Concrete elliptical noise model `Z_{i,n} = √W_{i,n} · g_{i,n}` satisfying every verbatim
hypothesis of the SolveAll problem (independent vectors `Z_{1,n}, ..., Z_{n,n}`, zero mean,
identity covariance, and uniform `L^∞` bound `|(Z_{i,n})_j| ≤ 3`, hence 6th moment `≤ 729`). -/
noncomputable def ellipticalNoiseModel (p : ℕ → ℕ) : NoiseModel p where
  Ω n := Fin n → (Fin (2 * triGridSize n) × (Fin (p n) → Bool))
  instFin n := inferInstance
  prob n ω := ∏ i : Fin n, ellFactorProb p n (ω i)
  prob_nonneg n ω := Finset.prod_nonneg fun i _ => ellFactorProb_nonneg p n (ω i)
  sum_prob n := sum_prod_weights_eq_one (fun _ => ellFactorProb p n) (fun _ => sum_ellFactorProb p n)
  Z n i ω j := Real.sqrt (triScale (triGridSize n) (ellRatio n) (ω i).1) * signVal ((ω i).2 j)
  indep_Z n := finMutuallyIndep_pi (fun _ => ellFactorProb p n) (fun _ => sum_ellFactorProb p n)
    (fun _ x j => Real.sqrt (triScale (triGridSize n) (ellRatio n) x.1) * signVal (x.2 j))
  mean_zero n i j := by
    have h1 := finExpect_pi_coord (fun _ : Fin n => ellFactorProb p n)
      (fun _ => sum_ellFactorProb p n) i
      (fun x => Real.sqrt (triScale (triGridSize n) (ellRatio n) x.1) * signVal (x.2 j))
    rw [h1]
    unfold finExpect ellFactorProb
    rw [Fintype.sum_prod_type]
    have hfact : ∀ k : Fin (2 * triGridSize n),
        ∑ g : Fin (p n) → Bool,
          triWeight₀ (triGridSize n) k * rademacherVecProb (p n) g *
            (Real.sqrt (triScale (triGridSize n) (ellRatio n) k) * signVal (g j)) =
        (triWeight₀ (triGridSize n) k * Real.sqrt (triScale (triGridSize n) (ellRatio n) k)) *
          finExpect (rademacherVecProb (p n)) (fun g => signVal (g j)) := by
      intro k
      unfold finExpect
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun g _ => by ring
    simp_rw [hfact, expect_rademacherVec_coord, mul_zero, Finset.sum_const_zero]
  cov_eq_id n i j k := by
    have h1 := finExpect_pi_coord (fun _ : Fin n => ellFactorProb p n)
      (fun _ => sum_ellFactorProb p n) i
      (fun x => (Real.sqrt (triScale (triGridSize n) (ellRatio n) x.1) * signVal (x.2 j)) *
                (Real.sqrt (triScale (triGridSize n) (ellRatio n) x.1) * signVal (x.2 k)))
    rw [h1]
    unfold finExpect ellFactorProb
    rw [Fintype.sum_prod_type]
    have hfact : ∀ a : Fin (2 * triGridSize n),
        ∑ g : Fin (p n) → Bool,
          triWeight₀ (triGridSize n) a * rademacherVecProb (p n) g *
            ((Real.sqrt (triScale (triGridSize n) (ellRatio n) a) * signVal (g j)) *
             (Real.sqrt (triScale (triGridSize n) (ellRatio n) a) * signVal (g k))) =
        (triWeight₀ (triGridSize n) a * triScale (triGridSize n) (ellRatio n) a) *
          finExpect (rademacherVecProb (p n)) (fun g => signVal (g j) * signVal (g k)) := by
      intro a
      unfold finExpect
      rw [Finset.mul_sum]
      have hpos : 0 ≤ triScale (triGridSize n) (ellRatio n) a :=
        (triScale_pos (triGridSize_ge_one n) (one_lt_ellRatio n).le a).le
      refine Finset.sum_congr rfl fun g _ => ?_
      have hsq : Real.sqrt (triScale (triGridSize n) (ellRatio n) a) *
          Real.sqrt (triScale (triGridSize n) (ellRatio n) a) =
          triScale (triGridSize n) (ellRatio n) a := Real.mul_self_sqrt hpos
      calc triWeight₀ (triGridSize n) a * rademacherVecProb (p n) g *
              ((Real.sqrt (triScale (triGridSize n) (ellRatio n) a) * signVal (g j)) *
               (Real.sqrt (triScale (triGridSize n) (ellRatio n) a) * signVal (g k)))
          = triWeight₀ (triGridSize n) a * rademacherVecProb (p n) g *
              ((Real.sqrt (triScale (triGridSize n) (ellRatio n) a) *
                Real.sqrt (triScale (triGridSize n) (ellRatio n) a)) *
               (signVal (g j) * signVal (g k))) := by ring
        _ = triWeight₀ (triGridSize n) a * triScale (triGridSize n) (ellRatio n) a *
              (rademacherVecProb (p n) g * (signVal (g j) * signVal (g k))) := by
              rw [hsq]; ring
    simp_rw [hfact, ← Finset.sum_mul, expect_rademacherVec_mul]
    have he := expect_triScale_eq_one (triGridSize_ge_one n) (one_lt_ellRatio n).le
    unfold finExpect at he
    rw [he, one_mul]
  moment_bound := by
    refine ⟨729, fun n i j => ?_⟩
    refine finExpect_le_const
      (fun ω => Finset.prod_nonneg fun r _ => ellFactorProb_nonneg p n (ω r))
      (sum_prod_weights_eq_one (fun _ => ellFactorProb p n) (fun _ => sum_ellFactorProb p n))
      fun ω => ?_
    rw [abs_mul, abs_signVal, mul_one, abs_of_nonneg (Real.sqrt_nonneg _)]
    have hle9 : triScale (triGridSize n) (ellRatio n) (ω i).1 ≤ 9 :=
      le_trans (triScale_le_pow (triGridSize_ge_one n) (one_lt_ellRatio n).le _)
        (ellRatio_pow_le_nine n)
    have hle3 : Real.sqrt (triScale (triGridSize n) (ellRatio n) (ω i).1) ≤ 3 := by
      rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 3)]
      exact Real.sqrt_le_sqrt (by norm_num; exact hle9)
    calc (Real.sqrt (triScale (triGridSize n) (ellRatio n) (ω i).1)) ^ 6
        ≤ 3 ^ 6 := pow_le_pow_left₀ (Real.sqrt_nonneg _) hle3 6
      _ = 729 := by norm_num

/-- Uniform `L^∞` bound for `ellipticalNoiseModel`: every entry satisfies `|(Z_{i,n})_j| ≤ 3`
deterministically (so moments of EVERY order are uniformly bounded). -/
lemma ellipticalNoiseModel_Linf_bound (p : ℕ → ℕ) (n : ℕ) (i : Fin n) (j : Fin (p n))
    (ω : (ellipticalNoiseModel p).Ω n) :
    |(ellipticalNoiseModel p).Z n i ω j| ≤ 3 := by
  change |Real.sqrt (triScale (triGridSize n) (ellRatio n) (ω i).1) * signVal ((ω i).2 j)| ≤ 3
  rw [abs_mul, abs_signVal, mul_one, abs_of_nonneg (Real.sqrt_nonneg _)]
  have hle9 : triScale (triGridSize n) (ellRatio n) (ω i).1 ≤ 9 :=
    le_trans (triScale_le_pow (triGridSize_ge_one n) (one_lt_ellRatio n).le _)
      (ellRatio_pow_le_nine n)
  rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 3)]
  exact Real.sqrt_le_sqrt (by norm_num; exact hle9)

/-- Exact non-asymptotic Le Cam lower bound for `ellipticalNoiseModel` on the isotropic pair
`Sig₀ = m • 1` vs. `Sig₁ = (m * r_n) • 1`: for EVERY `n ≥ 1`, EVERY `m > 0`, and EVERY
estimator `Est : (Fin n → (Fin (p n) → ℝ)) → Matrix (Fin (p n)) (Fin (p n)) ℝ`,
`max(R_n(Est; m I), R_n(Est; m r_n I)) ≥ p_n / (16 * m^2 * (triGridSize n + 1)^2)`. -/
theorem elliptical_nonasymptotic_lower_bound (p : ℕ → ℕ) {n : ℕ} (hn : 1 ≤ n)
    {m : ℝ} (hm : 0 < m)
    (Est : (Fin n → (Fin (p n) → ℝ)) → Matrix (Fin (p n)) (Fin (p n)) ℝ) :
    let s₀ : ℝ := m
    let s₁ : ℝ := m * ellRatio n
    let h₀ : IsPosDef (s₀ • (1 : Matrix (Fin (p n)) (Fin (p n)) ℝ)) := isPosDef_smul_one hm
    let h₁ : IsPosDef (s₁ • (1 : Matrix (Fin (p n)) (Fin (p n)) ℝ)) :=
      isPosDef_smul_one (mul_pos hm (lt_trans zero_lt_one (one_lt_ellRatio n)))
    (p n : ℝ) / (16 * m ^ 2 * ((triGridSize n : ℝ) + 1) ^ 2) ≤
      max (frobRisk (ellipticalNoiseModel p) n (s₀ • 1) h₀ Est)
          (frobRisk (ellipticalNoiseModel p) n (s₁ • 1) h₁ Est) := by
  intro s₀ s₁ h₀ h₁
  set M := triGridSize n
  set r := ellRatio n
  have hM1 : 1 ≤ M := triGridSize_ge_one n
  have hr1 : 1 < r := one_lt_ellRatio n
  have hs₁_pos : 0 < s₁ := mul_pos hm (lt_trans zero_lt_one hr1)
  -- Equivalence splitting `ω : Fin n → (Fin (2 * M) × (Fin (p n) → Bool))` into `(ks, G)`.
  let e : ((Fin n → Fin (2 * M)) × (Fin n → Fin (p n) → Bool)) ≃ (ellipticalNoiseModel p).Ω n :=
    { toFun := fun q i => (q.1 i, q.2 i)
      invFun := fun ω => (fun i => (ω i).1, fun i => (ω i).2)
      left_inv := fun ⟨_, _⟩ => rfl
      right_inv := fun _ => rfl }
  -- Parametrized observation map `phi G exps`.
  let phi : (Fin n → Fin (p n) → Bool) → (Fin n → ℕ) → (Fin n → (Fin (p n) → ℝ)) :=
    fun G exps i j =>
      Real.sqrt (m * (r ^ (exps i) / triScaleNorm M r)) * signVal (G i j)
  have hobs₀ : ∀ ks G,
      obs (ellipticalNoiseModel p) n (s₀ • 1) h₀ (e (ks, G)) =
      phi G (fun i => (ks i).1) := by
    intro ks G
    funext i j
    unfold obs phi
    rw [posDefSqrt_smul_one hm h₀, Matrix.smul_mulVec, Matrix.one_mulVec]
    change Real.sqrt m * (Real.sqrt (triScale M r (ks i)) * signVal (G i j)) =
      Real.sqrt (m * (r ^ (ks i).1 / triScaleNorm M r)) * signVal (G i j)
    rw [← mul_assoc, ← Real.sqrt_mul hm.le]
    rfl
  have hobs₁ : ∀ ks G,
      obs (ellipticalNoiseModel p) n (s₁ • 1) h₁ (e (ks, G)) =
      phi G (fun i => (ks i).1 + 1) := by
    intro ks G
    funext i j
    unfold obs phi
    rw [posDefSqrt_smul_one hs₁_pos h₁, Matrix.smul_mulVec, Matrix.one_mulVec]
    change Real.sqrt (m * r) * (Real.sqrt (triScale M r (ks i)) * signVal (G i j)) =
      Real.sqrt (m * (r ^ ((ks i).1 + 1) / triScaleNorm M r)) * signVal (G i j)
    rw [← mul_assoc, ← Real.sqrt_mul hs₁_pos.le, mul_assoc, mul_triScale_eq r (ks i)]
  -- Factor `prob n (e (ks, G))` as `(∏ i, triWeight₀ M (ks i)) * (∏ i, rademacherVecProb (p n) (G i))`.
  have hprob : ∀ ks G,
      (ellipticalNoiseModel p).prob n (e (ks, G)) =
      (∏ i : Fin n, triWeight₀ M (ks i)) * (∏ i : Fin n, rademacherVecProb (p n) (G i)) := by
    intro ks G
    change ∏ i : Fin n, triWeight₀ M (ks i) * rademacherVecProb (p n) (G i) = _
    exact Finset.prod_mul_distrib
  -- Rewrite both risks as sums over `G` of inner sums over `ks`.
  have hR₀ : frobRisk (ellipticalNoiseModel p) n (s₀ • 1) h₀ Est =
      ∑ G : Fin n → Fin (p n) → Bool, (∏ i, rademacherVecProb (p n) (G i)) *
        finExpect (fun ks : Fin n → Fin (2 * M) => ∏ i, triWeight₀ M (ks i))
          (fun ks => frobSq (Est (phi G (fun i => (ks i).1)) - (s₀ • 1)⁻¹)) := by
    unfold frobRisk finExpect
    rw [← Equiv.sum_comp e, Fintype.sum_prod_type_right]
    refine Finset.sum_congr rfl fun G _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun ks _ => ?_
    dsimp only
    rw [hprob, hobs₀]
    ring
  have hR₁ : frobRisk (ellipticalNoiseModel p) n (s₁ • 1) h₁ Est =
      ∑ G : Fin n → Fin (p n) → Bool, (∏ i, rademacherVecProb (p n) (G i)) *
        finExpect (fun ks : Fin n → Fin (2 * M) => ∏ i, triWeight₁ M (ks i))
          (fun ks => frobSq (Est (phi G (fun i => (ks i).1)) - (s₁ • 1)⁻¹)) := by
    unfold frobRisk finExpect
    rw [← Equiv.sum_comp e, Fintype.sum_prod_type_right]
    refine Finset.sum_congr rfl fun G _ => ?_
    have hinner : ∑ ks : Fin n → Fin (2 * M),
        (ellipticalNoiseModel p).prob n (e (ks, G)) *
          frobSq (Est (obs (ellipticalNoiseModel p) n (s₁ • 1) h₁ (e (ks, G))) - (s₁ • 1)⁻¹) =
        (∏ i, rademacherVecProb (p n) (G i)) *
          ∑ ks : Fin n → Fin (2 * M), (∏ i, triWeight₀ M (ks i)) *
            frobSq (Est (phi G (fun i => (ks i).1 + 1)) - (s₁ • 1)⁻¹) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun ks _ => ?_
      rw [hprob, hobs₁]
      ring
    rw [hinner, sum_pi_triWeight₀_shift (fun exps => frobSq (Est (phi G exps) - (s₁ • 1)⁻¹))]
  -- Apply 2-point Le Cam lower bound inside each `G`.
  have hp₀_nn : ∀ ks : Fin n → Fin (2 * M), 0 ≤ ∏ i, triWeight₀ M (ks i) :=
    fun ks => Finset.prod_nonneg fun i _ => triWeight₀_nonneg hM1 (ks i)
  have hp₁_nn : ∀ ks : Fin n → Fin (2 * M), 0 ≤ ∏ i, triWeight₁ M (ks i) :=
    fun ks => Finset.prod_nonneg fun i _ => triWeight₁_nonneg hM1 (ks i)
  have hs₀_1 : ∑ ks : Fin n → Fin (2 * M), ∏ i, triWeight₀ M (ks i) = 1 :=
    sum_prod_weights_eq_one (fun _ => triWeight₀ M) (fun _ => sum_triWeight₀_eq_one hM1)
  have hs₁_1 : ∑ ks : Fin n → Fin (2 * M), ∏ i, triWeight₁ M (ks i) = 1 :=
    sum_prod_weights_eq_one (fun _ => triWeight₁ M) (fun _ => sum_triWeight₁_eq_one hM1)
  have hbhat : (1 / 4 : ℝ) ≤ (∑ ks : Fin n → Fin (2 * M),
      Real.sqrt ((∏ i, triWeight₀ M (ks i)) * (∏ i, triWeight₁ M (ks i)))) ^ 2 := by
    rw [bhattacharyya_pi (triWeight₀_nonneg hM1) (triWeight₁_nonneg hM1), ← pow_mul, mul_comm n 2]
    exact tri_bhattacharyya_pow_ge_quarter hn
  -- Compute exact Frobenius separation `frobSq ((s₀ • 1)⁻¹ - (s₁ • 1)⁻¹)`.
  have hfrob_sep : frobSq ((s₀ • (1 : Matrix (Fin (p n)) (Fin (p n)) ℝ))⁻¹ -
      (s₁ • (1 : Matrix (Fin (p n)) (Fin (p n)) ℝ))⁻¹) =
      (p n : ℝ) / (m ^ 2 * ((M : ℝ) + 1) ^ 2) := by
    rw [inv_smul_one hm.ne', inv_smul_one hs₁_pos.ne', ← sub_smul, frobSq_smul_one]
    have hMpos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM1
    have hM1pos : (0 : ℝ) < (M : ℝ) + 1 := by linarith
    have hdiff : s₀⁻¹ - s₁⁻¹ = 1 / (m * ((M : ℝ) + 1)) := by
      change m⁻¹ - (m * (1 + (M : ℝ)⁻¹))⁻¹ = 1 / (m * ((M : ℝ) + 1))
      field_simp [hm.ne', hMpos.ne', hM1pos.ne']
      ring
    rw [hdiff, div_pow, one_pow, mul_pow]
    ring
  have hsum_ge : (1 / 8 : ℝ) * ((p n : ℝ) / (m ^ 2 * ((M : ℝ) + 1) ^ 2)) ≤
      frobRisk (ellipticalNoiseModel p) n (s₀ • 1) h₀ Est +
      frobRisk (ellipticalNoiseModel p) n (s₁ • 1) h₁ Est := by
    rw [hR₀, hR₁, ← Finset.sum_add_distrib]
    have hG_sum : ∑ G : Fin n → Fin (p n) → Bool, ∏ i, rademacherVecProb (p n) (G i) = 1 :=
      sum_prod_weights_eq_one (fun _ => rademacherVecProb (p n)) (fun _ => sum_rademacherVecProb (p n))
    have hG_nn : ∀ G : Fin n → Fin (p n) → Bool, 0 ≤ ∏ i, rademacherVecProb (p n) (G i) :=
      fun G => Finset.prod_nonneg fun i _ => by unfold rademacherVecProb; positivity
    have hG_bound : ∀ G : Fin n → Fin (p n) → Bool,
        (1 / 8 : ℝ) * ((p n : ℝ) / (m ^ 2 * ((M : ℝ) + 1) ^ 2)) ≤
        finExpect (fun ks : Fin n → Fin (2 * M) => ∏ i, triWeight₀ M (ks i))
          (fun ks => frobSq (Est (phi G (fun i => (ks i).1)) - (s₀ • 1)⁻¹)) +
        finExpect (fun ks : Fin n → Fin (2 * M) => ∏ i, triWeight₁ M (ks i))
          (fun ks => frobSq (Est (phi G (fun i => (ks i).1)) - (s₁ • 1)⁻¹)) := by
      intro G
      have hlc := leCam_frob_lower_bound hp₀_nn hp₁_nn hs₀_1 hs₁_1
        (fun ks => Est (phi G (fun i => (ks i).1))) (s₀ • 1)⁻¹ (s₁ • 1)⁻¹
      rw [hfrob_sep] at hlc
      calc (1 / 8 : ℝ) * ((p n : ℝ) / (m ^ 2 * ((M : ℝ) + 1) ^ 2))
          = (1 / 2 : ℝ) * ((p n : ℝ) / (m ^ 2 * ((M : ℝ) + 1) ^ 2)) * (1 / 4 : ℝ) := by ring
        _ ≤ (1 / 2 : ℝ) * ((p n : ℝ) / (m ^ 2 * ((M : ℝ) + 1) ^ 2)) *
            (∑ ks : Fin n → Fin (2 * M),
              Real.sqrt ((∏ i, triWeight₀ M (ks i)) * (∏ i, triWeight₁ M (ks i)))) ^ 2 :=
            mul_le_mul_of_nonneg_left hbhat (by positivity)
        _ ≤ _ := hlc
    have hle_sum : ∑ G : Fin n → Fin (p n) → Bool,
        (∏ i, rademacherVecProb (p n) (G i)) *
          ((1 / 8 : ℝ) * ((p n : ℝ) / (m ^ 2 * ((M : ℝ) + 1) ^ 2))) ≤
        ∑ G : Fin n → Fin (p n) → Bool,
          ((∏ i, rademacherVecProb (p n) (G i)) *
            finExpect (fun ks : Fin n → Fin (2 * M) => ∏ i, triWeight₀ M (ks i))
              (fun ks => frobSq (Est (phi G (fun i => (ks i).1)) - (s₀ • 1)⁻¹)) +
           (∏ i, rademacherVecProb (p n) (G i)) *
            finExpect (fun ks : Fin n → Fin (2 * M) => ∏ i, triWeight₁ M (ks i))
              (fun ks => frobSq (Est (phi G (fun i => (ks i).1)) - (s₁ • 1)⁻¹))) := by
      refine Finset.sum_le_sum fun G _ => ?_
      rw [← mul_add]
      exact mul_le_mul_of_nonneg_left (hG_bound G) (hG_nn G)
    rw [← Finset.sum_mul, hG_sum, one_mul] at hle_sum
    exact hle_sum
  have hmax : (1 / 16 : ℝ) * ((p n : ℝ) / (m ^ 2 * ((M : ℝ) + 1) ^ 2)) ≤
      max (frobRisk (ellipticalNoiseModel p) n (s₀ • 1) h₀ Est)
          (frobRisk (ellipticalNoiseModel p) n (s₁ • 1) h₁ Est) := by
    have hle0 := le_max_left (frobRisk (ellipticalNoiseModel p) n (s₀ • 1) h₀ Est)
      (frobRisk (ellipticalNoiseModel p) n (s₁ • 1) h₁ Est)
    have hle1 := le_max_right (frobRisk (ellipticalNoiseModel p) n (s₀ • 1) h₀ Est)
      (frobRisk (ellipticalNoiseModel p) n (s₁ • 1) h₁ Est)
    linarith
  have hrew : (p n : ℝ) / (16 * m ^ 2 * ((M : ℝ) + 1) ^ 2) =
      (1 / 16 : ℝ) * ((p n : ℝ) / (m ^ 2 * ((M : ℝ) + 1) ^ 2)) := by
    have hM1p : (0 : ℝ) < (M : ℝ) + 1 := by positivity
    field_simp [hm.ne', hM1p.ne']
  rw [hrew]
  exact hmax

/-- Helper: if a benchmark class achieves arbitrarily small risk at `Sig`, then the supremum over
`b : B` of `ENNReal.ofReal (R_n(T_n; Sig) - R_n(b; Sig))` is at least `ENNReal.ofReal (R_n(T_n; Sig))`. -/
private lemma ofReal_le_iSup_of_forall_pos_exists_risk_le {B : Type*}
    {R : ℝ} {rb : B → ℝ} (hinf : ∀ ε : ℝ, 0 < ε → ∃ b : B, rb b ≤ ε) :
    ENNReal.ofReal R ≤ ⨆ b : B, ENNReal.ofReal (R - rb b) := by
  refine le_of_forall_pos_le_add fun δ hδ => ?_
  by_cases htop : δ = ⊤
  · simp [htop]
  · set ε : ℝ := δ.toReal
    have hε : 0 < ε := ENNReal.toReal_pos hδ.ne' htop
    obtain ⟨b, hb⟩ := hinf ε hε
    have hR : R ≤ (R - rb b) + ε := by linarith
    calc ENNReal.ofReal R
        ≤ ENNReal.ofReal ((R - rb b) + ε) := ENNReal.ofReal_le_ofReal hR
      _ ≤ ENNReal.ofReal (R - rb b) + ENNReal.ofReal ε := ENNReal.ofReal_add_le
      _ ≤ (⨆ b' : B, ENNReal.ofReal (R - rb b')) + δ := by
          gcongr
          · exact le_iSup (fun b' : B => ENNReal.ofReal (R - rb b')) b
          · exact (ENNReal.ofReal_toReal htop).le

/-- Helper: for any `m < M_hi`, eventually `m * ellRatio n ≤ M_hi`. -/
private lemma eventually_mul_ellRatio_le {m M_hi : ℝ} (hmM : m < M_hi) :
    ∀ᶠ n : ℕ in atTop, m * ellRatio n ≤ M_hi := by
  obtain ⟨K, hK⟩ := exists_nat_gt (m / (M_hi - m))
  filter_upwards [eventually_ge_atTop (K ^ 2)] with n hn
  have hsqrt : K ≤ Nat.sqrt n := Nat.le_sqrt.mpr (by simpa [sq] using hn)
  have hM : (K : ℝ) < (triGridSize n : ℝ) := by
    have : K < triGridSize n := by unfold triGridSize; omega
    exact_mod_cast this
  have hMpos : (0 : ℝ) < (triGridSize n : ℝ) := Nat.cast_pos.mpr (triGridSize_ge_one n)
  have hdiff : 0 < M_hi - m := sub_pos.mpr hmM
  have hdiv : m / (M_hi - m) < (triGridSize n : ℝ) := lt_trans hK hM
  have h1 : m < (triGridSize n : ℝ) * (M_hi - m) := (div_lt_iff₀ hdiff).mp hdiv
  have h2 : m * (triGridSize n : ℝ)⁻¹ < M_hi - m := by
    rw [mul_comm, ← div_eq_inv_mul, div_lt_iff₀ hMpos]
    linarith
  unfold ellRatio
  linarith

/-- Helper: asymptotic limit of the Route A lower bound `(p n) / (16 m^2 (M_n + 1)^2) → c / (64 m^2)`. -/
private lemma tendsto_routeA_lb {p : ℕ → ℕ} {c m : ℝ} (hm : 0 < m)
    (hp : Tendsto (fun n : ℕ => (p n : ℝ) / (n : ℝ)) atTop (nhds c)) :
    Tendsto (fun n : ℕ => (p n : ℝ) / (16 * m ^ 2 * ((triGridSize n : ℝ) + 1) ^ 2))
      atTop (nhds (c / (64 * m ^ 2))) := by
  have hden : Tendsto (fun n : ℕ => 16 * m ^ 2 * (((triGridSize n : ℝ) + 1) ^ 2 / (n : ℝ)))
      atTop (nhds (16 * m ^ 2 * 4)) :=
    tendsto_const_nhds.mul tendsto_triGridSize_succ_sq_div
  have hden_ne : 16 * m ^ 2 * 4 ≠ 0 := by positivity
  have hquot : Tendsto
      (fun n : ℕ => ((p n : ℝ) / (n : ℝ)) / (16 * m ^ 2 * (((triGridSize n : ℝ) + 1) ^ 2 / (n : ℝ))))
      atTop (nhds (c / (16 * m ^ 2 * 4))) := hp.div hden hden_ne
  have hnorm : c / (16 * m ^ 2 * 4) = c / (64 * m ^ 2) := by ring
  rw [hnorm] at hquot
  refine hquot.congr' ?_
  filter_upwards [eventually_ge_atTop 1] with n hn
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hM1 : (0 : ℝ) < (triGridSize n : ℝ) + 1 := by positivity
  field_simp [hn_pos.ne', hm.ne', hM1.ne']

/-- **Route A Master Theorem (Verbatim Model vs. `ℬ_lin`, `ℬ_lin⁺`, and `ℬ_ridge_scaled`)**:
For EVERY `c > 1`, EVERY dimension sequence `p_n / n → c`, EVERY spectral interval `0 < m < M_hi`,
and EVERY sequence of transformations `T_n` of `S_n†`, under `ellipticalNoiseModel p` (which satisfies
every verbatim assumption of the SolveAll problem, including `|(Z_{i,n})_j| ≤ 3` deterministically):
  - Against canonical linear shrinkage `ℬ_lin`, strictly positive linear shrinkage `ℬ_lin⁺`, AND
    strictly positive scaled ridge `ℬ_ridge_scaled`, the worst-case excess Frobenius risk has
    `liminf ≥ c / (64 * m^2) > 0` and `limsup ≥ c / (64 * m^2) > 0`.
  - Consequently, uniform risk dominance is FALSE for all three benchmark families. -/
theorem disproof_verbatim_elliptical_all_benchmarks {p : ℕ → ℕ} {c m M_hi : ℝ}
    (hc : 1 < c) (hp : Tendsto (fun n : ℕ => (p n : ℝ) / (n : ℝ)) atTop (nhds c))
    (hm : 0 < m) (hmM : m < M_hi)
    (T : ∀ n, Matrix (Fin (p n)) (Fin (p n)) ℝ → Matrix (Fin (p n)) (Fin (p n)) ℝ) :
    (ENNReal.ofReal (c / (64 * m ^ 2)) ≤
        Filter.liminf (worstCaseRegret (ellipticalNoiseModel p) m M_hi hm
          LinearShrinkageBench (linearShrinkageEst p) T) atTop ∧
     ¬ UniformRiskDominates (ellipticalNoiseModel p) m M_hi hm
          LinearShrinkageBench (linearShrinkageEst p) T) ∧
    (ENNReal.ofReal (c / (64 * m ^ 2)) ≤
        Filter.liminf (worstCaseRegret (ellipticalNoiseModel p) m M_hi hm
          PosLinearShrinkageBench (posLinearShrinkageEst p) T) atTop ∧
     ¬ UniformRiskDominates (ellipticalNoiseModel p) m M_hi hm
          PosLinearShrinkageBench (posLinearShrinkageEst p) T) ∧
    (ENNReal.ofReal (c / (64 * m ^ 2)) ≤
        Filter.liminf (worstCaseRegret (ellipticalNoiseModel p) m M_hi hm
          ScaledRidgeBench (scaledRidgeEst p) T) atTop ∧
     ¬ UniformRiskDominates (ellipticalNoiseModel p) m M_hi hm
          ScaledRidgeBench (scaledRidgeEst p) T) := by
  have hL : 0 < c / (64 * m ^ 2) := div_pos (lt_trans zero_lt_one hc) (by positivity)
  have hlb_lim := tendsto_routeA_lb hm hp
  -- Show the eventual `worstCaseRegret` lower bound uniformly for any benchmark class with
  -- infimum risk `0` at every isotropic covariance `s • 1` (`s > 0`).
  have hgen : ∀ (B : Type)
      (bench : B → ∀ n, (Fin n → (Fin (p n) → ℝ)) → Matrix (Fin (p n)) (Fin (p n)) ℝ),
      (∀ (n : ℕ) (s : ℝ) (hs : 0 < s) (hS : IsPosDef (s • (1 : Matrix (Fin (p n)) (Fin (p n)) ℝ)))
          (ε : ℝ) (hε : 0 < ε),
        ∃ b : B, frobRisk (ellipticalNoiseModel p) n (s • 1) hS (bench b n) ≤ ε) →
      ENNReal.ofReal (c / (64 * m ^ 2)) ≤
        Filter.liminf (worstCaseRegret (ellipticalNoiseModel p) m M_hi hm B bench T) atTop ∧
      ¬ UniformRiskDominates (ellipticalNoiseModel p) m M_hi hm B bench T := by
    intro B bench hinf
    have hev : ∀ᶠ n : ℕ in atTop,
        ENNReal.ofReal ((p n : ℝ) / (16 * m ^ 2 * ((triGridSize n : ℝ) + 1) ^ 2)) ≤
        worstCaseRegret (ellipticalNoiseModel p) m M_hi hm B bench T n := by
      filter_upwards [eventually_ge_atTop 1, eventually_mul_ellRatio_le hmM] with n hn hs1_le
      set s₀ : ℝ := m
      set s₁ : ℝ := m * ellRatio n
      have hs₁_pos : 0 < s₁ := mul_pos hm (lt_trans zero_lt_one (one_lt_ellRatio n))
      have hms₁ : m ≤ s₁ := by
        dsimp only [s₁]; nlinarith [one_lt_ellRatio n]
      -- Construct two valid covariance sequences in `InSpectralClass p m M_hi` hitting `s₀ • 1` and `s₁ • 1` at `n`.
      let seq₀ : ∀ k, Matrix (Fin (p k)) (Fin (p k)) ℝ := fun _ => m • 1
      have hseq₀ : InSpectralClass p m M_hi seq₀ :=
        fun _ => inSpectralBounds_smul_one le_rfl hmM.le
      let seq₁ : ∀ k, Matrix (Fin (p k)) (Fin (p k)) ℝ :=
        fun k => if h : k = n then h ▸ (s₁ • 1) else m • 1
      have hseq₁ : InSpectralClass p m M_hi seq₁ := fun k => by
        dsimp only [seq₁]
        split_ifs with h
        · subst h; exact inSpectralBounds_smul_one hms₁ hs1_le
        · exact inSpectralBounds_smul_one le_rfl hmM.le
      have hseq₁_n : seq₁ n = s₁ • 1 := by simp [seq₁]
      let Est_n : (Fin n → (Fin (p n) → ℝ)) → Matrix (Fin (p n)) (Fin (p n)) ℝ :=
        fun X => T n (moorePenrose (sampleCov X))
      have hmax := elliptical_nonasymptotic_lower_bound p hn hm Est_n
      dsimp only at hmax
      -- Bound `worstCaseRegret n` below by `ENNReal.ofReal (R₀)` and `ENNReal.ofReal (R₁)`.
      have hge₀ : ENNReal.ofReal (frobRisk (ellipticalNoiseModel p) n (s₀ • 1) (isPosDef_smul_one hm) Est_n) ≤
          worstCaseRegret (ellipticalNoiseModel p) m M_hi hm B bench T n := by
        unfold worstCaseRegret
        refine le_trans ?_ (le_iSup_of_le ⟨seq₀, hseq₀⟩ le_rfl)
        exact ofReal_le_iSup_of_forall_pos_exists_risk_le fun ε hε =>
          hinf n s₀ hm (inSpectralBounds_isPosDef hm (hseq₀ n)) ε hε
      have hge₁ : ENNReal.ofReal (frobRisk (ellipticalNoiseModel p) n (s₁ • 1) (isPosDef_smul_one hs₁_pos) Est_n) ≤
          worstCaseRegret (ellipticalNoiseModel p) m M_hi hm B bench T n := by
        unfold worstCaseRegret
        refine le_trans ?_ (le_iSup_of_le ⟨seq₁, hseq₁⟩ le_rfl)
        have heq_frob : ∀ E,
            frobRisk (ellipticalNoiseModel p) n (seq₁ n) (inSpectralBounds_isPosDef hm (hseq₁ n)) E =
            frobRisk (ellipticalNoiseModel p) n (s₁ • 1) (isPosDef_smul_one hs₁_pos) E := fun E =>
          frobRisk_congr_sig (ellipticalNoiseModel p) n hseq₁_n _ _ E
        simp_rw [heq_frob]
        exact ofReal_le_iSup_of_forall_pos_exists_risk_le fun ε hε =>
          hinf n s₁ hs₁_pos (isPosDef_smul_one hs₁_pos) ε hε
      rcases le_total
          (frobRisk (ellipticalNoiseModel p) n (s₀ • 1) (isPosDef_smul_one hm) Est_n)
          (frobRisk (ellipticalNoiseModel p) n (s₁ • 1) (isPosDef_smul_one hs₁_pos) Est_n) with hle | hle
      · rw [max_eq_right hle] at hmax
        exact le_trans (ENNReal.ofReal_le_ofReal hmax) hge₁
      · rw [max_eq_left hle] at hmax
        exact le_trans (ENNReal.ofReal_le_ofReal hmax) hge₀
    have hres := not_uniformRiskDominates_of_tendsto_lower_bound (ellipticalNoiseModel p)
      m M_hi (c / (64 * m ^ 2)) hm hL B bench T _ hlb_lim hev
    exact ⟨hres.1, hres.2.2⟩
  refine ⟨?_, ?_, ?_⟩
  · exact hgen LinearShrinkageBench (linearShrinkageEst p) fun n s hs hS ε hε =>
      ⟨fun _ => (0, s⁻¹), by rw [frobRisk_linearShrinkage_zero_at_isotropic _ n hs hS]; exact hε.le⟩
  · exact hgen PosLinearShrinkageBench (posLinearShrinkageEst p) fun n s hs hS ε hε =>
      exists_posLinearShrinkage_risk_le _ n hs hε hS
  · exact hgen ScaledRidgeBench (scaledRidgeEst p) fun n s hs hS ε hε =>
      exists_scaledRidge_risk_le _ n hs hε hS

/-- Direct corollary: no transformed Moore-Penrose estimator sequence uniformly dominates
`ℬ_lin` under the verbatim SolveAll model. -/
theorem disproof_verbatim_linear_shrinkage {p : ℕ → ℕ} {c m M_hi : ℝ}
    (hc : 1 < c) (hp : Tendsto (fun n : ℕ => (p n : ℝ) / (n : ℝ)) atTop (nhds c))
    (hm : 0 < m) (hmM : m < M_hi) :
    ¬ ∃ T : ∀ n, Matrix (Fin (p n)) (Fin (p n)) ℝ → Matrix (Fin (p n)) (Fin (p n)) ℝ,
        UniformRiskDominates (ellipticalNoiseModel p) m M_hi hm
          LinearShrinkageBench (linearShrinkageEst p) T := by
  rintro ⟨T, hT⟩
  exact (disproof_verbatim_elliptical_all_benchmarks hc hp hm hmM T).1.2 hT

/-! ### Section 6: Route B1 — Strict i.i.d. Scalar-Entry Noise Model (Bodnar-Parolya Independent-Entries Regime) and Assouad Hypercube Disproof -/

/-- Squared step ratio `r2_n = (1 + 1 / M_n)^2` used for the i.i.d. scalar-entry model. -/
noncomputable def iidRatioSq (n : ℕ) : ℝ := (ellRatio n) ^ 2

lemma one_lt_iidRatioSq (n : ℕ) : 1 < iidRatioSq n := by
  unfold iidRatioSq
  have h1 : 1 < ellRatio n := one_lt_ellRatio n
  nlinarith

lemma iidRatioSq_pow_le_81 (n : ℕ) :
    (iidRatioSq n) ^ (2 * triGridSize n) ≤ 81 := by
  unfold iidRatioSq
  have h9 : (ellRatio n) ^ (2 * triGridSize n) ≤ 9 := ellRatio_pow_le_nine n
  have hnn : 0 ≤ (ellRatio n) ^ (2 * triGridSize n) :=
    pow_nonneg (lt_trans zero_lt_one (one_lt_ellRatio n)).le _
  calc ((ellRatio n) ^ 2) ^ (2 * triGridSize n)
      = ((ellRatio n) ^ (2 * triGridSize n)) ^ 2 := by rw [← pow_mul, ← pow_mul, mul_comm]
    _ ≤ 9 ^ 2 := by nlinarith
    _ = 81 := by norm_num

/-- Single scalar-entry probability weight on `Fin (2 * M_n) × Bool`. -/
noncomputable def iidScalarProb (n : ℕ) (x : Fin (2 * triGridSize n) × Bool) : ℝ :=
  triWeight₀ (triGridSize n) x.1 * (2 : ℝ)⁻¹

lemma iidScalarProb_nonneg (n : ℕ) (x : Fin (2 * triGridSize n) × Bool) :
    0 ≤ iidScalarProb n x :=
  mul_nonneg (triWeight₀_nonneg (triGridSize_ge_one n) x.1) (by positivity)

lemma sum_iidScalarProb (n : ℕ) :
    ∑ x : Fin (2 * triGridSize n) × Bool, iidScalarProb n x = 1 := by
  rw [Fintype.sum_prod_type]
  unfold iidScalarProb
  simp_rw [← Finset.mul_sum, sum_rademacher_prob, mul_one]
  exact sum_triWeight₀_eq_one (triGridSize_ge_one n)

/-- Single scalar entry random variable `z(k, b) = √(triScale M_n r2_n k) * signVal b`. -/
noncomputable def iidScalarVal (n : ℕ) (x : Fin (2 * triGridSize n) × Bool) : ℝ :=
  Real.sqrt (triScale (triGridSize n) (iidRatioSq n) x.1) * signVal x.2

lemma expect_iidScalarVal (n : ℕ) :
    finExpect (iidScalarProb n) (iidScalarVal n) = 0 := by
  unfold finExpect iidScalarProb iidScalarVal
  rw [Fintype.sum_prod_type]
  have hfact : ∀ k : Fin (2 * triGridSize n),
      ∑ b : Bool, triWeight₀ (triGridSize n) k * (2 : ℝ)⁻¹ *
        (Real.sqrt (triScale (triGridSize n) (iidRatioSq n) k) * signVal b) =
      (triWeight₀ (triGridSize n) k * Real.sqrt (triScale (triGridSize n) (iidRatioSq n) k)) *
        (∑ b : Bool, (2 : ℝ)⁻¹ * signVal b) := by
    intro k
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => by ring
  simp_rw [hfact, sum_rademacher_signVal, mul_zero, Finset.sum_const_zero]

lemma expect_iidScalarVal_sq (n : ℕ) :
    finExpect (iidScalarProb n) (fun x => iidScalarVal n x * iidScalarVal n x) = 1 := by
  unfold finExpect iidScalarProb iidScalarVal
  rw [Fintype.sum_prod_type]
  have hfact : ∀ k : Fin (2 * triGridSize n),
      ∑ b : Bool, triWeight₀ (triGridSize n) k * (2 : ℝ)⁻¹ *
        ((Real.sqrt (triScale (triGridSize n) (iidRatioSq n) k) * signVal b) *
         (Real.sqrt (triScale (triGridSize n) (iidRatioSq n) k) * signVal b)) =
      triWeight₀ (triGridSize n) k * triScale (triGridSize n) (iidRatioSq n) k := by
    intro k
    have hpos : 0 ≤ triScale (triGridSize n) (iidRatioSq n) k :=
      (triScale_pos (triGridSize_ge_one n) (one_lt_iidRatioSq n).le k).le
    have hsq : Real.sqrt (triScale (triGridSize n) (iidRatioSq n) k) *
        Real.sqrt (triScale (triGridSize n) (iidRatioSq n) k) =
        triScale (triGridSize n) (iidRatioSq n) k := Real.mul_self_sqrt hpos
    have hterm : ∀ b : Bool,
        triWeight₀ (triGridSize n) k * (2 : ℝ)⁻¹ *
          ((Real.sqrt (triScale (triGridSize n) (iidRatioSq n) k) * signVal b) *
           (Real.sqrt (triScale (triGridSize n) (iidRatioSq n) k) * signVal b)) =
        (triWeight₀ (triGridSize n) k * triScale (triGridSize n) (iidRatioSq n) k) *
          ((2 : ℝ)⁻¹ * (signVal b) ^ 2) := fun b => by
      calc triWeight₀ (triGridSize n) k * (2 : ℝ)⁻¹ *
              ((Real.sqrt (triScale (triGridSize n) (iidRatioSq n) k) * signVal b) *
               (Real.sqrt (triScale (triGridSize n) (iidRatioSq n) k) * signVal b))
          = triWeight₀ (triGridSize n) k * (2 : ℝ)⁻¹ *
              ((Real.sqrt (triScale (triGridSize n) (iidRatioSq n) k) *
                Real.sqrt (triScale (triGridSize n) (iidRatioSq n) k)) * (signVal b) ^ 2) := by ring
        _ = (triWeight₀ (triGridSize n) k * triScale (triGridSize n) (iidRatioSq n) k) *
              ((2 : ℝ)⁻¹ * (signVal b) ^ 2) := by rw [hsq]; ring
    simp_rw [hterm]
    rw [← Finset.mul_sum, sum_rademacher_signVal_sq, mul_one]
  simp_rw [hfact]
  exact expect_triScale_eq_one (triGridSize_ge_one n) (one_lt_iidRatioSq n).le

lemma abs_iidScalarVal_le_nine (n : ℕ) (x : Fin (2 * triGridSize n) × Bool) :
    |iidScalarVal n x| ≤ 9 := by
  unfold iidScalarVal
  rw [abs_mul, abs_signVal, mul_one, abs_of_nonneg (Real.sqrt_nonneg _)]
  have hle81 : triScale (triGridSize n) (iidRatioSq n) x.1 ≤ 81 :=
    le_trans (triScale_le_pow (triGridSize_ge_one n) (one_lt_iidRatioSq n).le _)
      (iidRatioSq_pow_le_81 n)
  rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 9)]
  exact Real.sqrt_le_sqrt (by norm_num; exact hle81)

/-- Vector probability weight for one observation `Fin (p n) → (Fin (2 * M_n) × Bool)` with
i.i.d. coordinates. -/
noncomputable def iidVecProb (p : ℕ → ℕ) (n : ℕ)
    (v : Fin (p n) → (Fin (2 * triGridSize n) × Bool)) : ℝ :=
  ∏ j : Fin (p n), iidScalarProb n (v j)

lemma iidVecProb_nonneg (p : ℕ → ℕ) (n : ℕ)
    (v : Fin (p n) → (Fin (2 * triGridSize n) × Bool)) :
    0 ≤ iidVecProb p n v :=
  Finset.prod_nonneg fun j _ => iidScalarProb_nonneg n (v j)

lemma sum_iidVecProb (p : ℕ → ℕ) (n : ℕ) :
    ∑ v : Fin (p n) → (Fin (2 * triGridSize n) × Bool), iidVecProb p n v = 1 :=
  sum_prod_weights_eq_one (fun _ => iidScalarProb n) (fun _ => sum_iidScalarProb n)

/-- Tightened noise model `iidEntryNoiseModel p` with **mutually independent scalar entries**
across BOTH observations `i ∈ Fin n` AND coordinates `j ∈ Fin (p n)` (satisfying Bodnar-Parolya's
strengthened independent-entries assumption (A2)), zero mean, identity covariance, and uniform
`L^∞` bound `|(Z_{i,n})_j| ≤ 9`. -/
noncomputable def iidEntryNoiseModel (p : ℕ → ℕ) : NoiseModel p where
  Ω n := Fin n → Fin (p n) → (Fin (2 * triGridSize n) × Bool)
  instFin n := inferInstance
  prob n ω := ∏ i : Fin n, iidVecProb p n (ω i)
  prob_nonneg n ω := Finset.prod_nonneg fun i _ => iidVecProb_nonneg p n (ω i)
  sum_prob n := sum_prod_weights_eq_one (fun _ => iidVecProb p n) (fun _ => sum_iidVecProb p n)
  Z n i ω j := iidScalarVal n (ω i j)
  indep_Z n := finMutuallyIndep_pi (fun _ => iidVecProb p n) (fun _ => sum_iidVecProb p n)
    (fun _ v j => iidScalarVal n (v j))
  mean_zero n i j := by
    rw [finExpect_pi_coord (fun _ : Fin n => iidVecProb p n) (fun _ => sum_iidVecProb p n) i
      (fun v => iidScalarVal n (v j))]
    exact (finExpect_pi_coord (fun _ : Fin (p n) => iidScalarProb n)
      (fun _ => sum_iidScalarProb n) j (iidScalarVal n)).trans (expect_iidScalarVal n)
  cov_eq_id n i j k := by
    rw [finExpect_pi_coord (fun _ : Fin n => iidVecProb p n) (fun _ => sum_iidVecProb p n) i
      (fun v => iidScalarVal n (v j) * iidScalarVal n (v k))]
    by_cases hjk : j = k
    · subst hjk
      simp only [↓reduceIte]
      exact (finExpect_pi_coord (fun _ : Fin (p n) => iidScalarProb n)
        (fun _ => sum_iidScalarProb n) j (fun x => iidScalarVal n x * iidScalarVal n x)).trans
        (expect_iidScalarVal_sq n)
    · simp only [hjk, ↓reduceIte]
      unfold iidVecProb
      rw [finExpect_pi_mul_distinct (fun _ : Fin (p n) => iidScalarProb n)
        (fun _ => sum_iidScalarProb n) hjk (iidScalarVal n) (iidScalarVal n),
        expect_iidScalarVal n, zero_mul]
  moment_bound := by
    refine ⟨9 ^ 6, fun n i j => ?_⟩
    refine finExpect_le_const
      (fun ω => Finset.prod_nonneg fun r _ => iidVecProb_nonneg p n (ω r))
      (sum_prod_weights_eq_one (fun _ => iidVecProb p n) (fun _ => sum_iidVecProb p n))
      fun ω => pow_le_pow_left₀ (abs_nonneg _) (abs_iidScalarVal_le_nine n (ω i j)) 6

/-- Certification that ALL `n * p_n` scalar entries `(Z_{i,n})_j` of `iidEntryNoiseModel p` are
jointly mutually independent across `(i, j) : Fin n × Fin (p n)`. -/
theorem iidEntryNoiseModel_indep_entries (p : ℕ → ℕ) (n : ℕ) :
    FinMutuallyIndep ((iidEntryNoiseModel p).prob n)
      (fun (ij : Fin n × Fin (p n)) ω => (iidEntryNoiseModel p).Z n ij.1 ω ij.2) := by
  -- Transport `finMutuallyIndep_pi` across `Equiv.curry : (Fin n × Fin (p n) → α) ≃ (Fin n → Fin (p n) → α)`.
  let e : (Fin n × Fin (p n) → (Fin (2 * triGridSize n) × Bool)) ≃ (iidEntryNoiseModel p).Ω n :=
    Equiv.curry (Fin n) (Fin (p n)) (Fin (2 * triGridSize n) × Bool)
  have hprob : ∀ u : Fin n × Fin (p n) → (Fin (2 * triGridSize n) × Bool),
      (iidEntryNoiseModel p).prob n (e u) = ∏ ij : Fin n × Fin (p n), iidScalarProb n (u ij) := by
    intro u
    change ∏ i : Fin n, ∏ j : Fin (p n), iidScalarProb n (u (i, j)) = _
    exact (Fintype.prod_prod_type (fun ij : Fin n × Fin (p n) => iidScalarProb n (u ij))).symm
  have hind := finMutuallyIndep_pi (fun (_ : Fin n × Fin (p n)) => iidScalarProb n)
    (fun _ => sum_iidScalarProb n) (fun (_ : Fin n × Fin (p n)) => iidScalarVal n)
  intro P _
  rw [← Equiv.sum_comp e]
  have h1 : ∀ ij : Fin n × Fin (p n),
      (∑ ω : (iidEntryNoiseModel p).Ω n,
        if P ij ((iidEntryNoiseModel p).Z n ij.1 ω ij.2) then (iidEntryNoiseModel p).prob n ω else 0) =
      ∑ u : Fin n × Fin (p n) → (Fin (2 * triGridSize n) × Bool),
        if P ij (iidScalarVal n (u ij)) then ∏ q, iidScalarProb n (u q) else 0 := by
    intro ij
    rw [← Equiv.sum_comp e]
    refine Finset.sum_congr rfl fun u _ => ?_
    rw [hprob u]
    rfl
  simp_rw [h1]
  have hlhs : (∑ u : Fin n × Fin (p n) → (Fin (2 * triGridSize n) × Bool),
        if ∀ ij : Fin n × Fin (p n), P ij ((iidEntryNoiseModel p).Z n ij.1 (e u) ij.2)
        then (iidEntryNoiseModel p).prob n (e u) else 0) =
      ∑ u : Fin n × Fin (p n) → (Fin (2 * triGridSize n) × Bool),
        if ∀ ij : Fin n × Fin (p n), P ij (iidScalarVal n (u ij))
        then ∏ q, iidScalarProb n (u q) else 0 := by
    refine Finset.sum_congr rfl fun u _ => ?_
    rw [hprob u]
    rfl
  rw [hlhs]
  exact hind P

/-- Uniform `L^∞` bound for `iidEntryNoiseModel p`: every entry satisfies `|(Z_{i,n})_j| ≤ 9`. -/
lemma iidEntryNoiseModel_Linf_bound (p : ℕ → ℕ) (n : ℕ) (i : Fin n) (j : Fin (p n))
    (ω : (iidEntryNoiseModel p).Ω n) :
    |(iidEntryNoiseModel p).Z n i ω j| ≤ 9 :=
  abs_iidScalarVal_le_nine n (ω i j)

/-- Hypercube pairing identity: averaging over `σ : Fin p → Bool` equals half the average of
`g (Function.update σ k false) + g (Function.update σ k true)`. -/
private lemma sum_bool_update_pair {p : ℕ} (k : Fin p) (g : (Fin p → Bool) → ℝ) :
    ∑ σ : Fin p → Bool, g σ =
    (1 / 2 : ℝ) * ∑ σ : Fin p → Bool, (g (Function.update σ k false) + g (Function.update σ k true)) := by
  let flip : (Fin p → Bool) ≃ (Fin p → Bool) :=
    { toFun := fun σ => Function.update σ k (!(σ k))
      invFun := fun σ => Function.update σ k (!(σ k))
      left_inv := fun σ => by
        funext j; by_cases h : j = k
        · subst h; simp
        · simp [Function.update_of_ne h]
      right_inv := fun σ => by
        funext j; by_cases h : j = k
        · subst h; simp
        · simp [Function.update_of_ne h] }
  have htwice : (2 : ℝ) * ∑ σ : Fin p → Bool, g σ =
      ∑ σ : Fin p → Bool, (g (Function.update σ k false) + g (Function.update σ k true)) := by
    have h1 : ∑ σ : Fin p → Bool, g σ = ∑ σ : Fin p → Bool, g (flip σ) :=
      (Equiv.sum_comp flip g).symm
    have hpair : ∀ σ : Fin p → Bool,
        g σ + g (flip σ) = g (Function.update σ k false) + g (Function.update σ k true) := by
      intro σ
      cases hσk : σ k with
      | false =>
        have hf : Function.update σ k false = σ := by
          funext j; by_cases h : j = k
          · subst h; simp [hσk]
          · simp [Function.update_of_ne h]
        have ht : flip σ = Function.update σ k true := by simp [flip, hσk]
        rw [hf, ht]
      | true =>
        have ht : Function.update σ k true = σ := by
          funext j; by_cases h : j = k
          · subst h; simp [hσk]
          · simp [Function.update_of_ne h]
        have hf : flip σ = Function.update σ k false := by simp [flip, hσk]
        rw [ht, hf, add_comm]
    calc (2 : ℝ) * ∑ σ : Fin p → Bool, g σ
        = (∑ σ : Fin p → Bool, g σ) + (∑ σ : Fin p → Bool, g (flip σ)) := by rw [← h1]; ring
      _ = ∑ σ : Fin p → Bool, (g σ + g (flip σ)) := (Finset.sum_add_distrib).symm
      _ = ∑ σ : Fin p → Bool, (g (Function.update σ k false) + g (Function.update σ k true)) :=
          Finset.sum_congr rfl fun σ _ => hpair σ
  linarith

/-- Finite pigeonhole / averaging principle: if a probability-weighted average is `≥ L`,
at least one point achieves `≥ L`. -/
private lemma exists_ge_of_finExpect_ge {α : Type*} [Fintype α] [Nonempty α]
    {w : α → ℝ} (hw : ∀ a, 0 ≤ w a) (hsum : ∑ a : α, w a = 1)
    {g : α → ℝ} {L : ℝ} (havg : L ≤ finExpect w g) :
    ∃ a : α, L ≤ g a := by
  by_contra h
  push_neg at h
  have hlt : finExpect w g < L := by
    unfold finExpect
    -- Some `a₀` has `w a₀ > 0` since `∑ w = 1`.
    have hex : ∃ a₀ : α, 0 < w a₀ := by
      by_contra hall
      push_neg at hall
      have h0 : ∑ a : α, w a ≤ 0 := Finset.sum_nonpos fun a _ => hall a
      linarith
    obtain ⟨a₀, ha₀⟩ := hex
    have hstrict : ∑ a : α, w a * g a < ∑ a : α, w a * L :=
      Finset.sum_lt_sum (fun a _ => mul_le_mul_of_nonneg_left (h a).le (hw a))
        ⟨a₀, Finset.mem_univ a₀, mul_lt_mul_of_pos_left (h a₀) ha₀⟩
    rwa [← Finset.sum_mul, hsum, one_mul] at hstrict
  linarith

/-- Diagonal hypercube covariance matrices for Route B1:
`d_σ(j) = if σ j then s₀ * r_n else s₀ / r_n`, where `s₀ = (m + M_hi) / 2`. -/
noncomputable def hypercubeDiag (m M_hi : ℝ) (p : ℕ → ℕ) (n : ℕ)
    (σ : Fin (p n) → Bool) (j : Fin (p n)) : ℝ :=
  if σ j then ((m + M_hi) / 2) * ellRatio n else ((m + M_hi) / 2) / ellRatio n

noncomputable def hypercubeCov (m M_hi : ℝ) (p : ℕ → ℕ) (n : ℕ)
    (σ : Fin (p n) → Bool) : Matrix (Fin (p n)) (Fin (p n)) ℝ :=
  Matrix.diagonal (hypercubeDiag m M_hi p n σ)

lemma hypercubeDiag_pos {m M_hi : ℝ} (hm : 0 < m) (hmM : m < M_hi) (p : ℕ → ℕ) (n : ℕ)
    (σ : Fin (p n) → Bool) (j : Fin (p n)) :
    0 < hypercubeDiag m M_hi p n σ j := by
  unfold hypercubeDiag
  have hs₀ : 0 < (m + M_hi) / 2 := by linarith
  have hr : 0 < ellRatio n := lt_trans zero_lt_one (one_lt_ellRatio n)
  split_ifs
  · exact mul_pos hs₀ hr
  · exact div_pos hs₀ hr

lemma hypercubeCov_isPosDef {m M_hi : ℝ} (hm : 0 < m) (hmM : m < M_hi) (p : ℕ → ℕ) (n : ℕ)
    (σ : Fin (p n) → Bool) :
    IsPosDef (hypercubeCov m M_hi p n σ) :=
  isPosDef_diagonal (hypercubeDiag_pos hm hmM p n σ)

/-- Exact non-asymptotic Assouad hypercube lower bound for `iidEntryNoiseModel p`:
for EVERY `n ≥ 1`, EVERY `0 < m < M_hi`, and EVERY estimator `Est`, there exists a corner
`σ₀ : Fin (p n) → Bool` of the diagonal hypercube such that
`R_n(Est; hypercubeCov m M_hi p n σ₀) ≥ p_n / ((triGridSize n + 1)^2 * (m + M_hi)^2)`. -/
theorem iid_entry_nonasymptotic_assouad_bound (p : ℕ → ℕ) {n : ℕ} (hn : 1 ≤ n)
    {m M_hi : ℝ} (hm : 0 < m) (hmM : m < M_hi)
    (Est : (Fin n → (Fin (p n) → ℝ)) → Matrix (Fin (p n)) (Fin (p n)) ℝ) :
    ∃ σ₀ : Fin (p n) → Bool,
      (p n : ℝ) / (((triGridSize n : ℝ) + 1) ^ 2 * (m + M_hi) ^ 2) ≤
      frobRisk (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ₀)
        (hypercubeCov_isPosDef hm hmM p n σ₀) Est := by
  set M := triGridSize n
  set r := ellRatio n
  set r2 := iidRatioSq n
  set s₀ : ℝ := (m + M_hi) / 2
  set vminus : ℝ := s₀ / r
  set vplus : ℝ := s₀ * r
  have hM1 : 1 ≤ M := triGridSize_ge_one n
  have hr1 : 1 < r := one_lt_ellRatio n
  have hr_pos : 0 < r := lt_trans zero_lt_one hr1
  have hr2_gt1 : 1 < r2 := one_lt_iidRatioSq n
  have hs₀_pos : 0 < s₀ := by dsimp only [s₀]; linarith
  have hvm_pos : 0 < vminus := div_pos hs₀_pos hr_pos
  have hvp_pos : 0 < vplus := mul_pos hs₀_pos hr_pos
  have hv_ratio : vplus = vminus * r2 := by
    dsimp only [vplus, vminus, r2, iidRatioSq, r]
    field_simp [hr_pos.ne']
  -- Step 1: Coordinate-k Le Cam lower bound for a fixed `σ` and fixed `k : Fin (p n)`.
  have hcoord_leCam : ∀ (k : Fin (p n)) (σ : Fin (p n) → Bool),
      (1 / 8 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2 ≤
      finExpect ((iidEntryNoiseModel p).prob n)
        (fun ω =>
          (Est (obs (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n (Function.update σ k false))
            (hypercubeCov_isPosDef hm hmM p n _) ω) k k - vminus⁻¹) ^ 2) +
      finExpect ((iidEntryNoiseModel p).prob n)
        (fun ω =>
          (Est (obs (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n (Function.update σ k true))
            (hypercubeCov_isPosDef hm hmM p n _) ω) k k - vplus⁻¹) ^ 2) := by
    intro k σ
    set σ₀ := Function.update σ k false
    set σ₁ := Function.update σ k true
    -- Equivalence splitting `ω : Fin n → Fin (p n) → (Fin (2 * M) × Bool)` into:
    --   `ks_k : Fin n → Fin (2 * M)` (scales at coord `k`),
    --   `bs_k : Fin n → Bool` (signs at coord `k`),
    --   `rest : {j : Fin (p n) // j ≠ k} → Fin n → (Fin (2 * M) × Bool)` (all other coords).
    let eCoord :
        ((Fin n → Fin (2 * M)) × ((Fin n → Bool) ×
          ({ j : Fin (p n) // j ≠ k } → Fin n → (Fin (2 * M) × Bool)))) ≃
        (iidEntryNoiseModel p).Ω n :=
      { toFun := fun q i j =>
          if h : j = k then (q.1 i, q.2.1 i) else q.2.2 ⟨j, h⟩ i
        invFun := fun ω =>
          (fun i => (ω i k).1, (fun i => (ω i k).2, fun j i => ω i j.1))
        left_inv := fun ⟨ks_k, bs_k, rest⟩ =>
          Prod.ext (funext fun i => by simp)
            (Prod.ext (funext fun i => by simp)
              (funext fun j => funext fun i => by simp [j.2]))
        right_inv := fun ω => by
          funext i j
          by_cases h : j = k
          · subst h; simp
          · simp [h] }
    -- Weight of the nuisance block `(bs_k, rest)`:
    let wNuis : ((Fin n → Bool) ×
        ({ j : Fin (p n) // j ≠ k } → Fin n → (Fin (2 * M) × Bool))) → ℝ :=
      fun nu => (∏ _i : Fin n, (2 : ℝ)⁻¹) *
        ∏ j : { j : Fin (p n) // j ≠ k }, ∏ i : Fin n, iidScalarProb n (nu.2 j i)
    have hwNuis_nn : ∀ nu, 0 ≤ wNuis nu := fun nu =>
      mul_nonneg (Finset.prod_nonneg fun _ _ => by positivity)
        (Finset.prod_nonneg fun _ _ => Finset.prod_nonneg fun _ _ => iidScalarProb_nonneg n _)
    have hwNuis_sum : ∑ nu, wNuis nu = 1 := by
      rw [Fintype.sum_prod_type]
      have h1 : ∑ _bs : Fin n → Bool, ∏ _i : Fin n, (2 : ℝ)⁻¹ = 1 :=
        sum_prod_weights_eq_one (fun (_ : Fin n) (_ : Bool) => (2 : ℝ)⁻¹)
          (fun _ => sum_rademacher_prob)
      have h2 : ∑ rest : { j : Fin (p n) // j ≠ k } → Fin n → (Fin (2 * M) × Bool),
          ∏ j : { j : Fin (p n) // j ≠ k }, ∏ i : Fin n, iidScalarProb n (rest j i) = 1 :=
        sum_prod_weights_eq_one
          (fun (_ : { j : Fin (p n) // j ≠ k }) (col : Fin n → (Fin (2 * M) × Bool)) =>
            ∏ i : Fin n, iidScalarProb n (col i))
          (fun _ => sum_prod_weights_eq_one (fun _ => iidScalarProb n) (fun _ => sum_iidScalarProb n))
      have hrow : ∀ _bs : Fin n → Bool,
          ∑ rest : { j : Fin (p n) // j ≠ k } → Fin n → (Fin (2 * M) × Bool),
            wNuis (_bs, rest) = ∏ _i : Fin n, (2 : ℝ)⁻¹ := fun _ => by
        dsimp only [wNuis]
        rw [← Finset.mul_sum, h2, mul_one]
      simp_rw [hrow]
      exact h1
    have hprob_split : ∀ ks_k nu,
        (iidEntryNoiseModel p).prob n (eCoord (ks_k, nu)) =
        (∏ i : Fin n, triWeight₀ M (ks_k i)) * wNuis nu := by
      intro ks_k nu
      change ∏ i : Fin n, ∏ j : Fin (p n), iidScalarProb n (eCoord (ks_k, nu) i j) = _
      rw [Finset.prod_comm]
      rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ k)]
      have hk_term : ∏ i : Fin n, iidScalarProb n (eCoord (ks_k, nu) i k) =
          (∏ i : Fin n, triWeight₀ M (ks_k i)) * (∏ _i : Fin n, (2 : ℝ)⁻¹) := by
        have hpt : ∀ i : Fin n, iidScalarProb n (eCoord (ks_k, nu) i k) =
            triWeight₀ M (ks_k i) * (2 : ℝ)⁻¹ := fun i => by simp [eCoord, iidScalarProb, M]
        simp_rw [hpt]
        exact Finset.prod_mul_distrib
      have hrest_term :
          ∏ j ∈ Finset.univ.erase k, ∏ i : Fin n, iidScalarProb n (eCoord (ks_k, nu) i j) =
          ∏ j : { j : Fin (p n) // j ≠ k }, ∏ i : Fin n, iidScalarProb n (nu.2 j i) := by
        refine Finset.prod_bij (fun j hj => (⟨j, Finset.ne_of_mem_erase hj⟩ : { j : Fin (p n) // j ≠ k }))
          (fun _ _ => Finset.mem_univ _)
          (fun a _ b _ hab => congrArg Subtype.val hab)
          (fun j _ => ⟨j.1, Finset.mem_erase.mpr ⟨j.2, Finset.mem_univ _⟩, rfl⟩)
          (fun j hj => ?_)
        have hne : j ≠ k := Finset.ne_of_mem_erase hj
        refine Finset.prod_congr rfl fun i _ => ?_
        simp [eCoord, hne]
      rw [hk_term, hrest_term]
      dsimp only [wNuis]
      ring
    -- Parametrized observation map `psi nu exps` depending on `k`-th coordinate exponents `exps : Fin n → ℕ`.
    let psi : ((Fin n → Bool) × ({ j : Fin (p n) // j ≠ k } → Fin n → (Fin (2 * M) × Bool))) →
        (Fin n → ℕ) → (Fin n → (Fin (p n) → ℝ)) :=
      fun nu exps i j =>
        if h : j = k then
          Real.sqrt (vminus * (r2 ^ (exps i) / triScaleNorm M r2)) * signVal (nu.1 i)
        else
          Real.sqrt (hypercubeDiag m M_hi p n σ j) * iidScalarVal n (nu.2 ⟨j, h⟩ i)
    have hobs_sig₀ : ∀ ks_k nu,
        obs (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ₀)
          (hypercubeCov_isPosDef hm hmM p n σ₀) (eCoord (ks_k, nu)) =
        psi nu (fun i => (ks_k i).1) := by
      intro ks_k nu
      funext i j
      unfold obs psi hypercubeCov
      rw [posDefSqrt_diagonal (hypercubeDiag_pos hm hmM p n σ₀), Matrix.mulVec_diagonal]
      by_cases h : j = k
      · subst h
        simp only [↓reduceDIte]
        have hd : hypercubeDiag m M_hi p n σ₀ j = vminus := by
          simp [hypercubeDiag, σ₀, vminus, s₀, r]
        rw [hd]
        have hZ : (iidEntryNoiseModel p).Z n i (eCoord (ks_k, nu)) j =
            Real.sqrt (triScale M r2 (ks_k i)) * signVal (nu.1 i) := by
          simp [iidEntryNoiseModel, iidScalarVal, eCoord, M, r2]
        rw [hZ, ← mul_assoc, ← Real.sqrt_mul hvm_pos.le]
        rfl
      · simp only [h, ↓reduceDIte]
        have hd : hypercubeDiag m M_hi p n σ₀ j = hypercubeDiag m M_hi p n σ j := by
          simp [hypercubeDiag, σ₀, Function.update_of_ne h]
        rw [hd]
        change Real.sqrt (hypercubeDiag m M_hi p n σ j) *
          iidScalarVal n (eCoord (ks_k, nu) i j) = _
        simp [eCoord, h]
    have hobs_sig₁ : ∀ ks_k nu,
        obs (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ₁)
          (hypercubeCov_isPosDef hm hmM p n σ₁) (eCoord (ks_k, nu)) =
        psi nu (fun i => (ks_k i).1 + 1) := by
      intro ks_k nu
      funext i j
      unfold obs psi hypercubeCov
      rw [posDefSqrt_diagonal (hypercubeDiag_pos hm hmM p n σ₁), Matrix.mulVec_diagonal]
      by_cases h : j = k
      · subst h
        simp only [↓reduceDIte]
        have hd : hypercubeDiag m M_hi p n σ₁ j = vplus := by
          simp [hypercubeDiag, σ₁, vplus, s₀, r]
        rw [hd]
        have hZ : (iidEntryNoiseModel p).Z n i (eCoord (ks_k, nu)) j =
            Real.sqrt (triScale M r2 (ks_k i)) * signVal (nu.1 i) := by
          simp [iidEntryNoiseModel, iidScalarVal, eCoord, M, r2]
        rw [hZ, ← mul_assoc, ← Real.sqrt_mul hvp_pos.le, hv_ratio, mul_assoc, mul_triScale_eq r2 (ks_k i)]
      · simp only [h, ↓reduceDIte]
        have hd : hypercubeDiag m M_hi p n σ₁ j = hypercubeDiag m M_hi p n σ j := by
          simp [hypercubeDiag, σ₁, Function.update_of_ne h]
        rw [hd]
        change Real.sqrt (hypercubeDiag m M_hi p n σ j) *
          iidScalarVal n (eCoord (ks_k, nu) i j) = _
        simp [eCoord, h]
    -- Rewrite both coordinate-`k` expectations via `eCoord` and `sum_pi_triWeight₀_shift`.
    have hE₀ :
        finExpect ((iidEntryNoiseModel p).prob n)
          (fun ω => (Est (obs (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ₀)
            (hypercubeCov_isPosDef hm hmM p n σ₀) ω) k k - vminus⁻¹) ^ 2) =
        ∑ nu, wNuis nu *
          finExpect (fun ks_k : Fin n → Fin (2 * M) => ∏ i, triWeight₀ M (ks_k i))
            (fun ks_k => (Est (psi nu (fun i => (ks_k i).1)) k k - vminus⁻¹) ^ 2) := by
      unfold finExpect
      rw [← Equiv.sum_comp eCoord, Fintype.sum_prod_type_right]
      refine Finset.sum_congr rfl fun nu _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun ks_k _ => ?_
      dsimp only
      rw [hprob_split, hobs_sig₀]
      ring
    have hE₁ :
        finExpect ((iidEntryNoiseModel p).prob n)
          (fun ω => (Est (obs (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ₁)
            (hypercubeCov_isPosDef hm hmM p n σ₁) ω) k k - vplus⁻¹) ^ 2) =
        ∑ nu, wNuis nu *
          finExpect (fun ks_k : Fin n → Fin (2 * M) => ∏ i, triWeight₁ M (ks_k i))
            (fun ks_k => (Est (psi nu (fun i => (ks_k i).1)) k k - vplus⁻¹) ^ 2) := by
      unfold finExpect
      rw [← Equiv.sum_comp eCoord, Fintype.sum_prod_type_right]
      refine Finset.sum_congr rfl fun nu _ => ?_
      have hinner : ∑ ks_k : Fin n → Fin (2 * M),
          (iidEntryNoiseModel p).prob n (eCoord (ks_k, nu)) *
            (Est (obs (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ₁)
              (hypercubeCov_isPosDef hm hmM p n σ₁) (eCoord (ks_k, nu))) k k - vplus⁻¹) ^ 2 =
          wNuis nu * ∑ ks_k : Fin n → Fin (2 * M),
            (∏ i, triWeight₀ M (ks_k i)) *
              (Est (psi nu (fun i => (ks_k i).1 + 1)) k k - vplus⁻¹) ^ 2 := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun ks_k _ => ?_
        dsimp only
        rw [hprob_split, hobs_sig₁]
        ring
      rw [hinner, sum_pi_triWeight₀_shift (fun exps => (Est (psi nu exps) k k - vplus⁻¹) ^ 2)]
    -- Apply scalar 2-point Le Cam inside each `nu`.
    have hp₀_nn : ∀ ks : Fin n → Fin (2 * M), 0 ≤ ∏ i, triWeight₀ M (ks i) :=
      fun ks => Finset.prod_nonneg fun i _ => triWeight₀_nonneg hM1 (ks i)
    have hp₁_nn : ∀ ks : Fin n → Fin (2 * M), 0 ≤ ∏ i, triWeight₁ M (ks i) :=
      fun ks => Finset.prod_nonneg fun i _ => triWeight₁_nonneg hM1 (ks i)
    have hs₀_1 : ∑ ks : Fin n → Fin (2 * M), ∏ i, triWeight₀ M (ks i) = 1 :=
      sum_prod_weights_eq_one (fun _ => triWeight₀ M) (fun _ => sum_triWeight₀_eq_one hM1)
    have hs₁_1 : ∑ ks : Fin n → Fin (2 * M), ∏ i, triWeight₁ M (ks i) = 1 :=
      sum_prod_weights_eq_one (fun _ => triWeight₁ M) (fun _ => sum_triWeight₁_eq_one hM1)
    have hbhat : (1 / 4 : ℝ) ≤ (∑ ks : Fin n → Fin (2 * M),
        Real.sqrt ((∏ i, triWeight₀ M (ks i)) * (∏ i, triWeight₁ M (ks i)))) ^ 2 := by
      rw [bhattacharyya_pi (triWeight₀_nonneg hM1) (triWeight₁_nonneg hM1), ← pow_mul, mul_comm n 2]
      exact tri_bhattacharyya_pow_ge_quarter hn
    rw [hE₀, hE₁, ← Finset.sum_add_distrib]
    have hnu_bound : ∀ nu,
        (1 / 8 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2 ≤
        finExpect (fun ks_k : Fin n → Fin (2 * M) => ∏ i, triWeight₀ M (ks_k i))
          (fun ks_k => (Est (psi nu (fun i => (ks_k i).1)) k k - vminus⁻¹) ^ 2) +
        finExpect (fun ks_k : Fin n → Fin (2 * M) => ∏ i, triWeight₁ M (ks_k i))
          (fun ks_k => (Est (psi nu (fun i => (ks_k i).1)) k k - vplus⁻¹) ^ 2) := by
      intro nu
      have hlc := leCam_sq_lower_bound hp₀_nn hp₁_nn hs₀_1 hs₁_1
        (fun ks_k => Est (psi nu (fun i => (ks_k i).1)) k k) vminus⁻¹ vplus⁻¹
      calc (1 / 8 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2
          = (1 / 2 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2 * (1 / 4 : ℝ) := by ring
        _ ≤ (1 / 2 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2 *
            (∑ ks : Fin n → Fin (2 * M),
              Real.sqrt ((∏ i, triWeight₀ M (ks i)) * (∏ i, triWeight₁ M (ks i)))) ^ 2 :=
            mul_le_mul_of_nonneg_left hbhat (by positivity)
        _ ≤ _ := hlc
    have hsum_nu := Finset.sum_le_sum (s := Finset.univ) fun nu _ =>
      mul_le_mul_of_nonneg_left (hnu_bound nu) (hwNuis_nn nu)
    simp_rw [mul_add] at hsum_nu
    rw [← Finset.sum_mul, hwNuis_sum, one_mul] at hsum_nu
    exact hsum_nu
  -- Step 2: Average `frobRisk` uniformly over `σ : Fin (p n) → Bool` and drop off-diagonal entries.
  have hdiag_drop : ∀ σ : Fin (p n) → Bool,
      ∑ k : Fin (p n), finExpect ((iidEntryNoiseModel p).prob n)
        (fun ω =>
          (Est (obs (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ)
            (hypercubeCov_isPosDef hm hmM p n σ) ω) k k - (hypercubeDiag m M_hi p n σ k)⁻¹) ^ 2) ≤
      frobRisk (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ)
        (hypercubeCov_isPosDef hm hmM p n σ) Est := by
    intro σ
    unfold frobRisk finExpect
    rw [Finset.sum_comm]
    refine Finset.sum_le_sum fun ω _ => ?_
    rw [← Finset.mul_sum]
    refine mul_le_mul_of_nonneg_left ?_ ((iidEntryNoiseModel p).prob_nonneg n ω)
    have hinv : (hypercubeCov m M_hi p n σ)⁻¹ =
        Matrix.diagonal (fun k => (hypercubeDiag m M_hi p n σ k)⁻¹) :=
      inv_diagonal fun k => (hypercubeDiag_pos hm hmM p n σ k).ne'
    have hsub_diag : ∀ k : Fin (p n),
        (Est (obs (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ)
          (hypercubeCov_isPosDef hm hmM p n σ) ω) - (hypercubeCov m M_hi p n σ)⁻¹) k k =
        Est (obs (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ)
          (hypercubeCov_isPosDef hm hmM p n σ) ω) k k - (hypercubeDiag m M_hi p n σ k)⁻¹ := by
      intro k
      rw [Matrix.sub_apply, hinv, Matrix.diagonal_apply_eq]
    have hsum_eq :
        ∑ k : Fin (p n),
          (Est (obs (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ)
            (hypercubeCov_isPosDef hm hmM p n σ) ω) k k - (hypercubeDiag m M_hi p n σ k)⁻¹) ^ 2 =
        ∑ k : Fin (p n),
          ((Est (obs (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ)
            (hypercubeCov_isPosDef hm hmM p n σ) ω) - (hypercubeCov m M_hi p n σ)⁻¹) k k) ^ 2 :=
      Finset.sum_congr rfl fun k _ => by rw [hsub_diag k]
    rw [hsum_eq]
    exact sum_diag_sq_le_frobSq _
  -- Step 3: Average over `σ : Fin (p n) → Bool` with uniform weight `rademacherVecProb (p n)`.
  have havg_ge : (p n : ℝ) * ((1 / 16 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2) ≤
      finExpect (rademacherVecProb (p n))
        (fun σ => frobRisk (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ)
          (hypercubeCov_isPosDef hm hmM p n σ) Est) := by
    have h1 : finExpect (rademacherVecProb (p n))
        (fun σ => ∑ k : Fin (p n), finExpect ((iidEntryNoiseModel p).prob n)
          (fun ω =>
            (Est (obs (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ)
              (hypercubeCov_isPosDef hm hmM p n σ) ω) k k - (hypercubeDiag m M_hi p n σ k)⁻¹) ^ 2)) ≤
        finExpect (rademacherVecProb (p n))
          (fun σ => frobRisk (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ)
            (hypercubeCov_isPosDef hm hmM p n σ) Est) :=
      Finset.sum_le_sum fun σ _ =>
        mul_le_mul_of_nonneg_left (hdiag_drop σ) (by unfold rademacherVecProb; positivity)
    refine le_trans ?_ h1
    unfold finExpect
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    have hconst : (p n : ℝ) * ((1 / 16 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2) =
        ∑ _k : Fin (p n), ((1 / 16 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2) := by
      simp
    rw [hconst]
    refine Finset.sum_le_sum fun k _ => ?_
    have hrad_const : ∀ σ : Fin (p n) → Bool, rademacherVecProb (p n) σ = (2 : ℝ)⁻¹ ^ (p n) :=
      fun _ => rfl
    simp_rw [hrad_const, ← Finset.mul_sum]
    rw [sum_bool_update_pair k]
    have hinner_ge : ∀ σ : Fin (p n) → Bool,
        (1 / 8 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2 ≤
        finExpect ((iidEntryNoiseModel p).prob n)
          (fun ω =>
            (Est (obs (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n (Function.update σ k false))
              (hypercubeCov_isPosDef hm hmM p n _) ω) k k -
              (hypercubeDiag m M_hi p n (Function.update σ k false) k)⁻¹) ^ 2) +
        finExpect ((iidEntryNoiseModel p).prob n)
          (fun ω =>
            (Est (obs (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n (Function.update σ k true))
              (hypercubeCov_isPosDef hm hmM p n _) ω) k k -
              (hypercubeDiag m M_hi p n (Function.update σ k true) k)⁻¹) ^ 2) := by
      intro σ
      have hf : hypercubeDiag m M_hi p n (Function.update σ k false) k = vminus := by
        simp [hypercubeDiag, vminus, s₀, r]
      have ht : hypercubeDiag m M_hi p n (Function.update σ k true) k = vplus := by
        simp [hypercubeDiag, vplus, s₀, r]
      rw [hf, ht]
      exact hcoord_leCam k σ
    have hsum_sig := Finset.sum_le_sum (s := Finset.univ) fun σ _ => hinner_ge σ
    have hcard : (∑ _σ : Fin (p n) → Bool, ((1 / 8 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2)) =
        (2 : ℝ) ^ (p n) * ((1 / 8 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2) := by
      simp
    rw [hcard] at hsum_sig
    have hmul := mul_le_mul_of_nonneg_left hsum_sig (by positivity : (0 : ℝ) ≤ (2 : ℝ)⁻¹ ^ (p n) * (1 / 2 : ℝ))
    have hcancel : (2 : ℝ)⁻¹ ^ (p n) * (1 / 2 : ℝ) * ((2 : ℝ) ^ (p n) * ((1 / 8 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2)) =
        (1 / 16 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2 := by
      have hp2 : (2 : ℝ)⁻¹ ^ (p n) * (2 : ℝ) ^ (p n) = 1 := by
        rw [← mul_pow, inv_mul_cancel₀ (by norm_num : (2 : ℝ) ≠ 0), one_pow]
      calc (2 : ℝ)⁻¹ ^ (p n) * (1 / 2 : ℝ) * ((2 : ℝ) ^ (p n) * ((1 / 8 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2))
          = ((2 : ℝ)⁻¹ ^ (p n) * (2 : ℝ) ^ (p n)) * ((1 / 16 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2) := by ring
        _ = (1 / 16 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2 := by rw [hp2, one_mul]
    rw [← mul_assoc]
    exact le_trans hcancel.ge hmul
  -- Step 4: Lower bound `(vminus⁻¹ - vplus⁻¹)^2 ≥ 16 / ((M + 1)^2 * (m + M_hi)^2)`.
  have hsep : (p n : ℝ) / (((M : ℝ) + 1) ^ 2 * (m + M_hi) ^ 2) ≤
      (p n : ℝ) * ((1 / 16 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2) := by
    have hMpos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM1
    have hM1pos : (0 : ℝ) < (M : ℝ) + 1 := by linarith
    have hmM_pos : 0 < m + M_hi := by linarith
    have hdiff : vminus⁻¹ - vplus⁻¹ = 2 * (2 * (M : ℝ) + 1) / ((M : ℝ) * ((M : ℝ) + 1) * (m + M_hi)) := by
      change ((m + M_hi) / 2 / (1 + (M : ℝ)⁻¹))⁻¹ - ((m + M_hi) / 2 * (1 + (M : ℝ)⁻¹))⁻¹ = _
      field_simp [hMpos.ne', hM1pos.ne', hmM_pos.ne']
      ring
    have hge_lin : 4 / (((M : ℝ) + 1) * (m + M_hi)) ≤ vminus⁻¹ - vplus⁻¹ := by
      rw [hdiff, div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith
    have hge_sq : 16 / (((M : ℝ) + 1) ^ 2 * (m + M_hi) ^ 2) ≤ (vminus⁻¹ - vplus⁻¹) ^ 2 := by
      have h1 : (4 / (((M : ℝ) + 1) * (m + M_hi))) ^ 2 ≤ (vminus⁻¹ - vplus⁻¹) ^ 2 :=
        pow_le_pow_left₀ (by positivity) hge_lin 2
      have h2 : (4 / (((M : ℝ) + 1) * (m + M_hi))) ^ 2 = 16 / (((M : ℝ) + 1) ^ 2 * (m + M_hi) ^ 2) := by
        rw [div_pow, mul_pow]; norm_num
      linarith
    calc (p n : ℝ) / (((M : ℝ) + 1) ^ 2 * (m + M_hi) ^ 2)
        = (p n : ℝ) * ((1 / 16 : ℝ) * (16 / (((M : ℝ) + 1) ^ 2 * (m + M_hi) ^ 2))) := by ring
      _ ≤ (p n : ℝ) * ((1 / 16 : ℝ) * (vminus⁻¹ - vplus⁻¹) ^ 2) := by
          gcongr
  -- Step 5: Pick a corner `σ₀` achieving at least the average.
  exact exists_ge_of_finExpect_ge
    (fun _ => by unfold rademacherVecProb; positivity)
    (sum_rademacherVecProb (p n))
    (le_trans hsep havg_ge)

/-- Helper: for `0 < m < M_hi`, eventually every corner of the diagonal hypercube lies in `[m, M_hi]`. -/
private lemma eventually_hypercube_inSpectralBounds {m M_hi : ℝ} (hm : 0 < m) (hmM : m < M_hi)
    (p : ℕ → ℕ) :
    ∀ᶠ n : ℕ in atTop, ∀ σ : Fin (p n) → Bool, InSpectralBounds m M_hi (hypercubeCov m M_hi p n σ) := by
  have hlt1 : (m + M_hi) / 2 < M_hi := by linarith
  have hlt2 : m < (m + M_hi) / 2 := by linarith
  filter_upwards [eventually_mul_ellRatio_le hlt1, eventually_mul_ellRatio_le hlt2] with n h1 h2 σ
  unfold hypercubeCov
  refine inSpectralBounds_diagonal fun j => ?_
  unfold hypercubeDiag
  have hr : 1 < ellRatio n := one_lt_ellRatio n
  have hr_pos : 0 < ellRatio n := lt_trans zero_lt_one hr
  split_ifs
  · constructor
    · calc m ≤ (m + M_hi) / 2 := hlt2.le
        _ ≤ ((m + M_hi) / 2) * ellRatio n := le_mul_of_one_le_right (by linarith) hr.le
    · exact h1
  · constructor
    · exact (le_div_iff₀ hr_pos).mpr h2
    · exact le_trans (div_le_self (by linarith) hr.le) hlt1.le

/-- Helper: asymptotic limit of the Route B1 Assouad lower bound:
`(p n) / ((triGridSize n + 1)^2 * (m + M_hi)^2) → c / (4 * (m + M_hi)^2)`. -/
private lemma tendsto_routeB1_lb {p : ℕ → ℕ} {c m M_hi : ℝ} (hm : 0 < m) (hmM : m < M_hi)
    (hp : Tendsto (fun n : ℕ => (p n : ℝ) / (n : ℝ)) atTop (nhds c)) :
    Tendsto (fun n : ℕ => (p n : ℝ) / (((triGridSize n : ℝ) + 1) ^ 2 * (m + M_hi) ^ 2))
      atTop (nhds (c / (4 * (m + M_hi) ^ 2))) := by
  have hmM_pos : 0 < m + M_hi := by linarith
  have hden : Tendsto (fun n : ℕ => (((triGridSize n : ℝ) + 1) ^ 2 / (n : ℝ)) * (m + M_hi) ^ 2)
      atTop (nhds (4 * (m + M_hi) ^ 2)) :=
    tendsto_triGridSize_succ_sq_div.mul tendsto_const_nhds
  have hden_ne : 4 * (m + M_hi) ^ 2 ≠ 0 := by positivity
  have hquot : Tendsto
      (fun n : ℕ => ((p n : ℝ) / (n : ℝ)) /
        ((((triGridSize n : ℝ) + 1) ^ 2 / (n : ℝ)) * (m + M_hi) ^ 2))
      atTop (nhds (c / (4 * (m + M_hi) ^ 2))) := hp.div hden hden_ne
  refine hquot.congr' ?_
  filter_upwards [eventually_ge_atTop 1] with n hn
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hM1 : (0 : ℝ) < (triGridSize n : ℝ) + 1 := by positivity
  field_simp [hn_pos.ne', hmM_pos.ne', hM1.ne']

/-- **Route B1 Master Theorem (Tightened Independent-Entries Model vs. Unrestricted Measurable `ℬ`)**:
Even when strengthening the data model beyond the verbatim SolveAll statement so that ALL `n * p_n`
scalar entries `(Z_{i,n})_j` are jointly mutually independent (`iidEntryNoiseModel_indep_entries`)
with zero mean, unit variance, and `|(Z_{i,n})_j| ≤ 9` deterministically:
for EVERY `c > 1`, EVERY `p_n / n → c`, EVERY `0 < m < M_hi`, and EVERY sequence `T_n`:
  - Against `ConstBench p` (hence against the unrestricted benchmark class of all measurable
    estimators), the worst-case excess Frobenius risk has
    `liminf ≥ c / (4 * (m + M_hi)^2) > 0` and `limsup ≥ c / (4 * (m + M_hi)^2) > 0`.
  - Consequently, uniform risk dominance is FALSE. -/
theorem disproof_iid_entries_unrestricted {p : ℕ → ℕ} {c m M_hi : ℝ}
    (hc : 1 < c) (hp : Tendsto (fun n : ℕ => (p n : ℝ) / (n : ℝ)) atTop (nhds c))
    (hm : 0 < m) (hmM : m < M_hi)
    (T : ∀ n, Matrix (Fin (p n)) (Fin (p n)) ℝ → Matrix (Fin (p n)) (Fin (p n)) ℝ) :
    ENNReal.ofReal (c / (4 * (m + M_hi) ^ 2)) ≤
      Filter.liminf (worstCaseRegret (iidEntryNoiseModel p) m M_hi hm
        (ConstBench p) (constEst p) T) atTop ∧
    ENNReal.ofReal (c / (4 * (m + M_hi) ^ 2)) ≤
      Filter.limsup (worstCaseRegret (iidEntryNoiseModel p) m M_hi hm
        (ConstBench p) (constEst p) T) atTop ∧
    ¬ UniformRiskDominates (iidEntryNoiseModel p) m M_hi hm
        (ConstBench p) (constEst p) T := by
  have hmM_pos : 0 < m + M_hi := by linarith
  have hL : 0 < c / (4 * (m + M_hi) ^ 2) := div_pos (lt_trans zero_lt_one hc) (by positivity)
  have hlb_lim := tendsto_routeB1_lb hm hmM hp
  have hev : ∀ᶠ n : ℕ in atTop,
      ENNReal.ofReal ((p n : ℝ) / (((triGridSize n : ℝ) + 1) ^ 2 * (m + M_hi) ^ 2)) ≤
      worstCaseRegret (iidEntryNoiseModel p) m M_hi hm (ConstBench p) (constEst p) T n := by
    filter_upwards [eventually_ge_atTop 1, eventually_hypercube_inSpectralBounds hm hmM p]
      with n hn hspec
    let Est_n : (Fin n → (Fin (p n) → ℝ)) → Matrix (Fin (p n)) (Fin (p n)) ℝ :=
      fun X => T n (moorePenrose (sampleCov X))
    obtain ⟨σ₀, hσ₀⟩ := iid_entry_nonasymptotic_assouad_bound p hn hm hmM Est_n
    let seq : ∀ k, Matrix (Fin (p k)) (Fin (p k)) ℝ :=
      fun k => if h : k = n then h ▸ hypercubeCov m M_hi p n σ₀ else m • 1
    have hseq : InSpectralClass p m M_hi seq := fun k => by
      dsimp only [seq]
      split_ifs with h
      · subst h; exact hspec σ₀
      · exact inSpectralBounds_smul_one le_rfl hmM.le
    have hseq_n : seq n = hypercubeCov m M_hi p n σ₀ := by simp [seq]
    let b₀ : ConstBench p := fun k => if h : k = n then h ▸ (hypercubeCov m M_hi p n σ₀)⁻¹ else 0
    have hbench0 : frobRisk (iidEntryNoiseModel p) n (seq n) (inSpectralBounds_isPosDef hm (hseq n))
        (constEst p b₀ n) = 0 := by
      rw [frobRisk_congr_sig (iidEntryNoiseModel p) n hseq_n _ (hypercubeCov_isPosDef hm hmM p n σ₀)]
      exact frobRisk_const_zero (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ₀)
        (hypercubeCov_isPosDef hm hmM p n σ₀)
    have hT_eq : frobRisk (iidEntryNoiseModel p) n (seq n) (inSpectralBounds_isPosDef hm (hseq n)) Est_n =
        frobRisk (iidEntryNoiseModel p) n (hypercubeCov m M_hi p n σ₀)
          (hypercubeCov_isPosDef hm hmM p n σ₀) Est_n :=
      frobRisk_congr_sig (iidEntryNoiseModel p) n hseq_n _ _ Est_n
    unfold worstCaseRegret
    refine le_trans ?_ (le_iSup_of_le ⟨seq, hseq⟩ (le_iSup_of_le b₀ le_rfl))
    change ENNReal.ofReal ((p n : ℝ) / (((triGridSize n : ℝ) + 1) ^ 2 * (m + M_hi) ^ 2)) ≤
      ENNReal.ofReal
        (frobRisk (iidEntryNoiseModel p) n (seq n) (inSpectralBounds_isPosDef hm (hseq n)) Est_n -
         frobRisk (iidEntryNoiseModel p) n (seq n) (inSpectralBounds_isPosDef hm (hseq n)) (constEst p b₀ n))
    rw [hT_eq, hbench0, sub_zero]
    exact ENNReal.ofReal_le_ofReal hσ₀
  exact not_uniformRiskDominates_of_tendsto_lower_bound (iidEntryNoiseModel p)
    m M_hi (c / (4 * (m + M_hi) ^ 2)) hm hL (ConstBench p) (constEst p) T _ hlb_lim hev

/-- **Master Combined Disproof (`SolveAll.MoorePenroseUniformRiskDominance.main_disproof`)**:
For EVERY aspect ratio `c ∈ (1, ∞)`, EVERY sequence `(p_n)` with `p_n / n → c`, and EVERY spectral
interval `0 < m < M_hi`:
  1. Under the verbatim SolveAll noise assumptions (realized by `ellipticalNoiseModel p`, with
     independent vectors, zero mean, identity covariance, and deterministic `L^∞` bound `≤ 3`),
     NO sequence `(T_n)` uniformly dominates canonical linear shrinkage `ℬ_lin`, strictly positive
     linear shrinkage `ℬ_lin⁺`, OR strictly positive scaled ridge `ℬ_ridge_scaled`; for every `(T_n)`,
     the worst-case excess Frobenius risk has `liminf ≥ c / (64 * m^2) > 0`.
  2. Under the strengthened Bodnar-Parolya independent-entries assumption (realized by
     `iidEntryNoiseModel p`, with ALL `n * p_n` scalar entries jointly mutually independent, zero
     mean, unit variance, and deterministic `L^∞` bound `≤ 9`), NO sequence `(T_n)` uniformly
     dominates the benchmark class of constant estimators `ℬ_const` (and hence any unrestricted
     benchmark class of measurable estimators); for every `(T_n)`, the worst-case excess Frobenius
     risk has `liminf ≥ c / (4 * (m + M_hi)^2) > 0`. -/
theorem main_disproof {p : ℕ → ℕ} {c m M_hi : ℝ}
    (hc : 1 < c) (hp : Tendsto (fun n : ℕ => (p n : ℝ) / (n : ℝ)) atTop (nhds c))
    (hm : 0 < m) (hmM : m < M_hi) :
    (¬ ∃ T : ∀ n, Matrix (Fin (p n)) (Fin (p n)) ℝ → Matrix (Fin (p n)) (Fin (p n)) ℝ,
        UniformRiskDominates (ellipticalNoiseModel p) m M_hi hm
          LinearShrinkageBench (linearShrinkageEst p) T) ∧
    (¬ ∃ T : ∀ n, Matrix (Fin (p n)) (Fin (p n)) ℝ → Matrix (Fin (p n)) (Fin (p n)) ℝ,
        UniformRiskDominates (ellipticalNoiseModel p) m M_hi hm
          PosLinearShrinkageBench (posLinearShrinkageEst p) T) ∧
    (¬ ∃ T : ∀ n, Matrix (Fin (p n)) (Fin (p n)) ℝ → Matrix (Fin (p n)) (Fin (p n)) ℝ,
        UniformRiskDominates (ellipticalNoiseModel p) m M_hi hm
          ScaledRidgeBench (scaledRidgeEst p) T) ∧
    (¬ ∃ T : ∀ n, Matrix (Fin (p n)) (Fin (p n)) ℝ → Matrix (Fin (p n)) (Fin (p n)) ℝ,
        UniformRiskDominates (iidEntryNoiseModel p) m M_hi hm
          (ConstBench p) (constEst p) T) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rintro ⟨T, hT⟩; exact (disproof_verbatim_elliptical_all_benchmarks hc hp hm hmM T).1.2 hT
  · rintro ⟨T, hT⟩; exact (disproof_verbatim_elliptical_all_benchmarks hc hp hm hmM T).2.1.2 hT
  · rintro ⟨T, hT⟩; exact (disproof_verbatim_elliptical_all_benchmarks hc hp hm hmM T).2.2.2 hT
  · rintro ⟨T, hT⟩; exact (disproof_iid_entries_unrestricted hc hp hm hmM T).2.2 hT

end SolveAll.MoorePenroseUniformRiskDominance
