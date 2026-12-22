import Mathlib.Data.Vector.Zip
import DLDS.Graph.DeductionGraph

 

open scoped Classical

namespace DLDS.Flow.Semantic


instance : Inhabited Formula where
  default := #"_"

/-- Activation bits for each inference rule type. - Intro rules require one input (the premise of the implication) - Elim rules require two inputs (the implication and its antecedent) - Repetition rules require one input (identity/structural rule). -/
inductive ActivationBits
  | intro (bit : Bool)
  | elim (bit1 : Bool) (bit2 : Bool)
  | repetition (bit : Bool)
  deriving DecidableEq


inductive RuleData (n : Nat)
  | intro (encoder : List.Vector Bool n)
  | elim
  | repetition


structure Rule (n : ℕ) where
  ruleId     : Nat
  activation : ActivationBits
  type       : RuleData n
  combine    : List (List.Vector Bool n) → List.Vector Bool n

/-- Circuit node: a collection of alternative inference rules at a formula position. The `nodupIds` invariant ensures rule IDs are unique within the node, which is essential for the XOR-based exactly-one-active check. -/
structure CircuitNode (n : ℕ) where
  rules    : List (Rule n)
  nodupIds : (rules.map (·.ruleId)).Nodup

/-- Constructor for implication introduction rule (⊃I). This realizes the ⊃I dependency update: discharge the antecedent by masking the incoming bitstring, `b' = b ∧ ¬b_α`. -/
def mkIntroRule {n : ℕ} (rid : Nat) (encoder : List.Vector Bool n) (bit : Bool) : Rule n :=
{
  ruleId     := rid,
  activation := ActivationBits.intro bit,
  type       := RuleData.intro encoder,
  combine    := fun deps =>
    match deps with
    | [d] => d.zipWith (fun b e => b && !e) encoder
    | _   => List.Vector.replicate n false
}

/-- Constructor for implication elimination rule (⊃E / modus ponens). This realizes the ⊃E merge of dependency bitstrings: `b = b₁ ∨ b₂`. -/
def mkElimRule {n : ℕ} (rid : Nat) (bit1 bit2 : Bool) : Rule n :=
{
  ruleId     := rid,
  activation := ActivationBits.elim bit1 bit2,
  type       := RuleData.elim,
  combine    := fun deps =>
    match deps with
    | [d1, d2] => d1.zipWith (· || ·) d2
    | _        => List.Vector.replicate n false
}

/-- Constructor for repetition rule (structural). The combine function passes the dependency vector unchanged. -/
def mkRepetitionRule {n : ℕ} (rid : Nat) (bit : Bool) : Rule n :=
{
  ruleId     := rid,
  activation := ActivationBits.repetition bit,
  type       := RuleData.repetition,
  combine    := fun deps =>
    match deps with
    | [d] => d
    | _   => List.Vector.replicate n false
}


end DLDS.Flow.Semantic
