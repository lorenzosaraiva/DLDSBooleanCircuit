import Mathlib.Tactic
import DLDS.Flow.Certificate.CertificateRobustness

 



set_option maxHeartbeats 0
set_option maxRecDepth 100000

section
namespace DLDS.Search.FailureCylinders



structure FailureWitness {Coordinate Alphabet : Type}
    [DecidableEq Coordinate]
    (oracle : Assignment Coordinate Alphabet → Bool)
    (anchor : Assignment Coordinate Alphabet) where
  support : Finset Coordinate
  anchorFailure : oracle anchor = true
  forcesFailure : ∀ other, AgreeOn support anchor other → oracle other = true


/-- The cylinder of all full assignments extending the witness's anchored partial assignment. -/
abbrev FailureCylinder {Coordinate Alphabet : Type}
    [DecidableEq Coordinate]
    {oracle : Assignment Coordinate Alphabet → Bool}
    {anchor : Assignment Coordinate Alphabet}
    (witness : FailureWitness oracle anchor) :=
  { other : Assignment Coordinate Alphabet //
    AgreeOn witness.support anchor other }

abbrev OracleFailureAssignments {Coordinate Alphabet : Type}
    (oracle : Assignment Coordinate Alphabet → Bool) :=
  { input : Assignment Coordinate Alphabet // oracle input = true }

/-- Identifies the assignments in a failure cylinder with assignments on the complement of the witness support. The inverse uses the anchor on the support. -/
def failureCylinderEquiv {Coordinate Alphabet : Type}
    [Fintype Coordinate] [DecidableEq Coordinate]
    {oracle : Assignment Coordinate Alphabet → Bool}
    {anchor : Assignment Coordinate Alphabet}
    (witness : FailureWitness oracle anchor) :
    FailureCylinder witness ≃ (↥witness.supportᶜ → Alphabet) where
  toFun other coordinate := other.1 coordinate.1
  invFun free :=
    ⟨fun coordinate =>
        if member : coordinate ∈ witness.support then
          anchor coordinate
        else
          free ⟨coordinate, by simpa using member⟩,
      by
        intro coordinate member
        simp [member]⟩
  left_inv other := by
    apply Subtype.ext
    funext coordinate
    by_cases member : coordinate ∈ witness.support
    · simp [member, other.2 coordinate member]
    · simp [member]
  right_inv free := by
    funext coordinate
    have outside : coordinate.1 ∉ witness.support :=
      Finset.mem_compl.mp coordinate.2
    simp [outside]

noncomputable instance failureCylinderFintype
    {Coordinate Alphabet : Type}
    [Fintype Coordinate] [Fintype Alphabet] [DecidableEq Coordinate]
    {oracle : Assignment Coordinate Alphabet → Bool}
    {anchor : Assignment Coordinate Alphabet}
    {witness : FailureWitness oracle anchor} :
    Fintype (FailureCylinder witness) :=
  Fintype.ofEquiv (↥witness.supportᶜ → Alphabet)
    (failureCylinderEquiv witness).symm

noncomputable instance oracleFailureAssignmentsFintype
    {Coordinate Alphabet : Type}
    [Fintype Coordinate] [Fintype Alphabet]
    {oracle : Assignment Coordinate Alphabet → Bool} :
    Fintype (OracleFailureAssignments oracle) :=
  Fintype.ofFinite _

/-- Exact cardinality of a one-sided failure cylinder. -/
theorem failureCylinder_card {Coordinate Alphabet : Type}
    [Fintype Coordinate] [DecidableEq Coordinate]
    [Fintype Alphabet] [DecidableEq Alphabet]
    {oracle : Assignment Coordinate Alphabet → Bool}
    {anchor : Assignment Coordinate Alphabet}
    (witness : FailureWitness oracle anchor) :
    Fintype.card (FailureCylinder witness) =
      Fintype.card Alphabet ^
        (Fintype.card Coordinate - witness.support.card) := by
  calc
    Fintype.card (FailureCylinder witness) =
        Fintype.card (↥witness.supportᶜ → Alphabet) :=
      Fintype.card_congr (failureCylinderEquiv witness)
    _ = Fintype.card Alphabet ^ Fintype.card ↥witness.supportᶜ :=
      Fintype.card_fun
    _ = Fintype.card Alphabet ^ witness.supportᶜ.card := by
      rw [Fintype.card_coe]
    _ = Fintype.card Alphabet ^
        (Fintype.card Coordinate - witness.support.card) := by
      congr 1
      exact Finset.card_compl witness.support

def failureCylinderToAssignments {Coordinate Alphabet : Type}
    [DecidableEq Coordinate]
    {oracle : Assignment Coordinate Alphabet → Bool}
    {anchor : Assignment Coordinate Alphabet}
    (witness : FailureWitness oracle anchor) :
    FailureCylinder witness → OracleFailureAssignments oracle :=
  fun other => ⟨other.1, witness.forcesFailure other.1 other.2⟩

theorem failureCylinderToAssignments_injective
    {Coordinate Alphabet : Type} [DecidableEq Coordinate]
    {oracle : Assignment Coordinate Alphabet → Bool}
    {anchor : Assignment Coordinate Alphabet}
    (witness : FailureWitness oracle anchor) :
    Function.Injective (failureCylinderToAssignments witness) := by
  intro left right equality
  apply Subtype.ext
  exact congrArg
    (fun bad : OracleFailureAssignments oracle => bad.1) equality

theorem failureAssignments_lower_bound {Coordinate Alphabet : Type}
    [Fintype Coordinate] [DecidableEq Coordinate]
    [Fintype Alphabet] [DecidableEq Alphabet]
    {oracle : Assignment Coordinate Alphabet → Bool}
    {anchor : Assignment Coordinate Alphabet}
    (witness : FailureWitness oracle anchor) :
    Fintype.card Alphabet ^
        (Fintype.card Coordinate - witness.support.card) ≤
      Fintype.card (OracleFailureAssignments oracle) := by
  rw [← failureCylinder_card witness]
  exact Fintype.card_le_of_injective
    (failureCylinderToAssignments witness)
    (failureCylinderToAssignments_injective witness)

/-- The fraction of assignments on which the oracle reports a failure. -/
noncomputable def oracleFailureDensity {Coordinate Alphabet : Type}
    [Fintype Coordinate] [Fintype Alphabet]
    (oracle : Assignment Coordinate Alphabet → Bool) : ℚ :=
  Fintype.card (OracleFailureAssignments oracle) /
    Fintype.card Alphabet ^ Fintype.card Coordinate

theorem failureDensity_lower_bound {Coordinate Alphabet : Type}
    [Fintype Coordinate] [DecidableEq Coordinate]
    [Fintype Alphabet] [DecidableEq Alphabet] [Nonempty Alphabet]
    {oracle : Assignment Coordinate Alphabet → Bool}
    {anchor : Assignment Coordinate Alphabet}
    (witness : FailureWitness oracle anchor) :
    (1 : ℚ) / Fintype.card Alphabet ^ witness.support.card ≤
      oracleFailureDensity oracle := by
  have alphabetPositive : 0 < Fintype.card Alphabet := Fintype.card_pos
  have supportLe : witness.support.card ≤ Fintype.card Coordinate :=
    Finset.card_le_univ _
  have lower := failureAssignments_lower_bound witness
  have cross :
      Fintype.card Alphabet ^ Fintype.card Coordinate ≤
        Fintype.card Alphabet ^ witness.support.card *
          Fintype.card (OracleFailureAssignments oracle) := by
    calc
      Fintype.card Alphabet ^ Fintype.card Coordinate =
          Fintype.card Alphabet ^ witness.support.card *
            Fintype.card Alphabet ^
              (Fintype.card Coordinate - witness.support.card) := by
        rw [← pow_add, Nat.add_sub_of_le supportLe]
      _ ≤ _ := Nat.mul_le_mul_left _ lower
  unfold oracleFailureDensity
  apply (div_le_div_iff₀ (by positivity :
      (0 : ℚ) < Fintype.card Alphabet ^ witness.support.card)
    (by positivity :
      (0 : ℚ) < Fintype.card Alphabet ^ Fintype.card Coordinate)).2
  norm_num
  exact_mod_cast (by simpa [Nat.mul_comm] using cross)











abbrev DependentAssignment (Coordinate : Type)
    (Alphabet : Coordinate → Type) := ∀ coordinate, Alphabet coordinate


abbrev DependentFailureAssignments {Coordinate : Type}
    {Alphabet : Coordinate → Type}
    (oracle : DependentAssignment Coordinate Alphabet → Bool) :=
  { input : DependentAssignment Coordinate Alphabet // oracle input = true }


noncomputable instance dependentFailureAssignmentsFintype
    {Coordinate : Type} [Fintype Coordinate]
    {Alphabet : Coordinate → Type} [∀ coordinate, Fintype (Alphabet coordinate)]
    {oracle : DependentAssignment Coordinate Alphabet → Bool} :
    Fintype (DependentFailureAssignments oracle) := Fintype.ofFinite _


end DLDS.Search.FailureCylinders
end

