import DLDS.Flow.Routes.ProductionFlowTree

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.GridCertificateSoundness
open DLDS.Compression.HorizontalCompressionInput DLDS.Flow.FlowBranchingGridBridge

namespace DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient

def subtree : (t : DLDS.NaturalDeduction.Tree) → Ports t → DLDS.NaturalDeduction.Tree
  | t@(.hyp _), _ => t
  | t@(.intro _ _ _), none => t
  | .intro _ _ t, some p => subtree t p
  | t@(.elim _ _ _ _), none => t
  | .elim _ _ t _, some (.inl p) => subtree t p
  | .elim _ _ _ u, some (.inr p) => subtree u p
def context (t : DLDS.NaturalDeduction.Tree) (p : Ports t) : Dep := _root_.DLDS.Flow.normalizeDep (subtree t p).dependencies
@[simp] theorem context_root (t : DLDS.NaturalDeduction.Tree) : context t (rootPort t)=_root_.DLDS.Flow.normalizeDep t.dependencies := by cases t <;> rfl


theorem context_canonical (t : DLDS.NaturalDeduction.Tree) (p : Ports t) : CanonicalDep (context t p) := normalizeDep_canonical _
theorem context_set_eq (t : DLDS.NaturalDeduction.Tree) (p q : Ports t) :
    depSetEq (context t p) (context t q)=true ↔ context t p=context t q :=
  ⟨canonicalDep_eq_of_depSetEq (context_canonical t p) (context_canonical t q),fun h => by rw [h]; exact depSetEq_self _⟩

def fixed {P : Type} (f : Formula) : Rule P → Dep
  | .hyp _ => _root_.DLDS.Flow.normalizeDep [f]
  | .intro a u _ => depRemove u.label a
  | .elim m n _ => mergeDependencies n.label m.label
theorem fixed_map {P Q : Type} (f : Formula) (p : Rule P) (map : P → Q) : fixed f (p.map map)=fixed f p := by cases p <;> rfl

theorem fixed_context (t : DLDS.NaturalDeduction.Tree) (p : Ports t) : fixed ((treeSpec t).formula p) ((treeSpec t).rule p)=context t p := by
  induction t with
  | hyp a => rfl
  | intro a b t ih =>
    cases p with
    | none => exact (normalize_dependencies_intro a b t).symm
    | some p => exact (fixed_map _ _ some).trans (ih p)
  | elim a b t u iht ihu =>
    cases p with
    | none => exact (normalize_dependencies_elim a b t u).symm
    | some p => cases p with
      | inl p => exact (fixed_map _ _ (some ∘ Sum.inl)).trans (iht p)
      | inr p => exact (fixed_map _ _ (some ∘ Sum.inr)).trans (ihu p)


theorem input_label (t : DLDS.NaturalDeduction.Tree) (p : Ports t) (u : Use (Ports t)) (hu : u∈((treeSpec t).rule p).inputs) : u.label=context t u.port := by
  induction t with
  | hyp a => simp [treeSpec,Rule.inputs] at hu
  | intro a b t ih =>
    cases p with
    | none =>
      have eq : u=⟨some (rootPort t),0,_root_.DLDS.Flow.normalizeDep t.dependencies⟩ := List.mem_singleton.mp hu
      subst u; exact (context_root t).symm
    | some p =>
      rw [show (treeSpec (.intro a b t)).rule (some p)=((treeSpec t).rule p).map some from rfl,inputs_map] at hu
      obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp hu
      exact ih p prior ho
  | elim a b t v iht ihv =>
    cases p with
    | none =>
      rcases List.mem_cons.mp hu with rfl | hu
      · exact (context_root t).symm
      · have eq := List.mem_singleton.mp hu; subst u; exact (context_root v).symm
    | some p => cases p with
      | inl p =>
        rw [show (treeSpec (.elim a b t v)).rule (some (.inl p))=((treeSpec t).rule p).map (some ∘ Sum.inl) from rfl,inputs_map] at hu
        obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp hu
        exact iht p prior ho
      | inr p =>
        rw [show (treeSpec (.elim a b t v)).rule (some (.inr p))=((treeSpec v).rule p).map (some ∘ Sum.inr) from rfl,inputs_map] at hu
        obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp hu
        exact ihv p prior ho

theorem original_label (t : DLDS.NaturalDeduction.Tree) (e : Deduction) (he : e∈(ndTreeToGraph t).EDGES) :
    ∃ p : Ports t, placement t 0 1 p=e.START ∧ context t p=e.DEPENDENCY := by
  change e∈(encodeNDTreeAt t 0 1).edges at he
  rw [← placement_edges] at he
  obtain ⟨p,hp,he⟩ := List.mem_flatMap.mp he
  obtain ⟨u,hu,rfl⟩ := List.mem_map.mp he
  exact ⟨u.port,rfl,(input_label t p u hu).symm⟩


end DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient
