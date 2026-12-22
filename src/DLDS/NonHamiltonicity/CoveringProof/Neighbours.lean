import DLDS.NonHamiltonicity.CoveringProof.CaseProof

 

namespace DLDS.NonHamiltonicity.Covering
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity DLDS.Encoding.StoredPayload
open PathGraph (Within)

def Supplies (edge : Nat → Nat → Bool) (n : Nat) (Γ : List Formula) (B : Nat) : Prop :=
  ∀ f∈context edge n, Available Γ B f

theorem Supplies.under {edge n Γ B} (s : Supplies edge n Γ B) (a : Formula) :
    Supplies edge n (a::Γ) B := fun f hf => (s f hf).under a

theorem Supplies.schema {edge n Γ B} (s : Supplies edge n Γ B) {f} (hf : Allowed edge n f) :
    Available Γ B f := s f (List.mem_append_left _ (schema_contains _ _ hf))

theorem context_supplies (edge : Nat → Nat → Bool) (n : Nat) :
    Supplies edge n (context edge n) (formulaWeight (goal edge n)) :=
  fun f hf => ⟨hf,member_weight _ _ f hf⟩

def nextPosition (n i : Nat) := if i=n then 1 else i+1
def precedingPosition (n i : Nat) := if i=1 then n else i-1

theorem next_within {n i} (hi : Within n i) : Within n (nextPosition n i) := by
  unfold Within nextPosition at *; split <;> omega

theorem preceding_within {n i} (hi : Within n i) : Within n (precedingPosition n i) := by
  unfold Within precedingPosition at *; split <;> omega

theorem next_preceding {n i} (hi : Within n i) : nextPosition n (precedingPosition n i)=i := by
  unfold nextPosition precedingPosition Within at *; split_ifs <;> omega

theorem neighbours_distinct {n i} (enough : 3≤n) (hi : Within n i) :
    precedingPosition n i ≠ nextPosition n i := by
  unfold precedingPosition nextPosition Within at *; split_ifs <;> omega

/-- Evidence at position one can be used at the closing position through its schema alias. -/
def successorLeaf (n i v : Nat) : DLDS.NaturalDeduction.Tree :=
  if i=n then .elim (position 1 v) (position (n+1) v)
    (.hyp (position 1 v >> position (n+1) v)) (.hyp (position 1 v))
  else .hyp (position (i+1) v)

def stepConflict (n i x y : Nat) : DLDS.NaturalDeduction.Tree :=
  if x=y ∧ i≠nextPosition n i then .elim (position (nextPosition n i) y) result
    (obstruction i x (nextPosition n i) y) (.hyp (position (nextPosition n i) y))
  else .elim (position (i+1) y) result (obstruction i x (i+1) y) (successorLeaf n i y)

theorem step_nodes (n i x y : Nat) : (stepConflict n i x y).nodeCount≤7 := by
  unfold stepConflict successorLeaf
  split_ifs <;> simp [DLDS.NaturalDeduction.Tree.nodeCount]

theorem checked_repeat {edge n Γ B} (s : Supplies edge n Γ B) {i j v}
    (hi : Within n i) (hj : Within n j) (hv : Within n v) (ne : i≠j)
    (left : Available Γ B (position i v)) (right : Available Γ B (position j v)) :
    Checked Γ B (.elim (position j v) result (obstruction i v j v) (.hyp (position j v))) result :=
  Checked.elim (Checked.elim (.hyp (s.schema (allowed_repeat edge n i j v hi hj hv ne))) (.hyp left)) (.hyp right)

theorem checked_step {edge n Γ B} (s : Supplies edge n Γ B) {i x y}
    (hi : Within n i) (hx : Within n x) (hy : Within n y)
    (missing : ¬sourceEdge (source edge n) x y)
    (left : Available Γ B (position i x)) (right : Available Γ B (position (nextPosition n i) y)) :
    Checked Γ B (stepConflict n i x y) result := by
  unfold stepConflict
  split
  · rename_i h
    obtain ⟨rfl,ne⟩ := h
    exact checked_repeat s hi (next_within hi) hx ne left right
  · have notEdge : graphEdge edge n x y=false := Bool.eq_false_iff.mpr (fun b => missing ((source_edge ..).mpr b))
    apply Checked.elim (Checked.elim (.hyp (s.schema (allowed_nonedge edge n i x y hi hx hy notEdge))) (.hyp left))
    unfold successorLeaf
    by_cases last : i=n
    · subst i
      simp only [ite_true]
      exact Checked.elim (.hyp (s.schema (allowed_alias edge n y hy))) (.hyp (by simpa [nextPosition] using right))
    · simp only [if_neg last]
      exact .hyp (by simpa [nextPosition,last] using right)

theorem checked_positionSplit {edge n Γ B i} (s : Supplies edge n Γ B) (hi : Within n i) (bs : Nat → DLDS.NaturalDeduction.Tree)
    (branch : ∀v∈vertices n, Available (position i v::Γ) B (position i v) →
      Checked (position i v::Γ) B (bs v) result) :
    Checked Γ B (positionSplit i n bs) result := by
  rw [position_split_eq]
  exact split_checked _ _ _ _ (s.schema (allowed_cases edge n i hi))
    (s.schema (allowed_totality edge n i hi)) branch

theorem checked_coverSplit {edge n Γ B w} (s : Supplies edge n Γ B) (hw : Within n w) (bs : Nat → DLDS.NaturalDeduction.Tree)
    (branch : ∀i∈vertices n, Available (position i w::Γ) B (position i w) →
      Checked (position i w::Γ) B (bs i) result) :
    Checked Γ B (splitTree (fun i => position i w) w (vertices n) bs) result := by
  apply split_checked _ _ _ _ _ (s.schema (allowed_totality edge n w hw)) branch
  exact s _ (List.mem_append_right _ (List.mem_map.mpr ⟨w,(vertices_member ..).mpr hw,rfl⟩))

end DLDS.NonHamiltonicity.Covering
