import DLDS.NonHamiltonicity.PositionalProof.FiniteGraph

 

section
namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional

def branchClosed (edge : Nat → Nat → Bool) (n : Nat) : Nat → List Nat → Nat → Bool
  | 0, xs, u => !edge u (xs.headD u)
  | fuel+1, xs, u => (vertices n).all fun v =>
      if v ∈ xs++[u] then true else if edge u v then branchClosed edge n fuel (xs++[u]) v else true

def generate? (edge : Nat → Nat → Bool) (n : Nat) : Option DLDS.NaturalDeduction.Tree :=
  if (vertices n).all (branchClosed edge n (n-1) []) then some (tree edge n) else none

variable (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) [DecidableRel g.edge]

theorem closed_branch (noCycle : ¬HasHamiltonianCycle g) (fuel : Nat) (xs : List Nat) (u : Nat)
    (size : xs.length+fuel+1=g.n)
    (unique : (xs++[u]).Nodup) (bounds : ∀ v∈xs++[u], PathGraph.Within g.n v)
    (walk : (xs++[u]).IsChain g.edge) : branchClosed (adjacency g) g.n fuel xs u=true := by
  induction fuel generalizing xs u with
  | zero =>
    simp only [branchClosed,Bool.not_eq_true']
    apply decide_eq_false
    intro closing
    apply noCycle
    apply cycle_of_order g (xs++[u]) (by simp; omega) unique bounds walk
    rw [List.getLastD_eq_getLast?,List.getLast?_concat]
    cases xs with
    | nil => exact closing
    | cons a rest => exact closing
  | succ f ih =>
    rw [branchClosed,List.all_eq_true]
    intro v hv
    split
    · rfl
    · rename_i fresh
      split
      · rename_i step
        apply ih (xs++[u]) v (by simp; omega)
        · apply List.nodup_append.mpr
          refine ⟨unique,by simp,?_⟩
          rintro a ha b hb rfl
          exact fresh ((List.mem_singleton.mp hb) ▸ ha)
        · intro a ha
          rcases List.mem_append.mp ha with h | h
          · exact bounds _ h
          · exact (List.mem_singleton.mp h) ▸ (vertices_member g.n v).mp hv
        · rw [List.append_assoc]
          exact List.isChain_append_cons_cons.mpr ⟨walk,of_decide_eq_true step,by simp⟩
      · rfl

theorem generated_tree (noCycle : ¬HasHamiltonianCycle g) :
    generate? (adjacency g) g.n = some (tree (adjacency g) g.n) := by
  unfold generate?
  rw [if_pos]
  rw [List.all_eq_true]
  intro u hu
  apply closed_branch g noCycle _ [] u (by have := g.atLeastThree; simp; omega) (by simp) _ (by simp)
  simpa using (vertices_member g.n u).mp hu
end DLDS.NonHamiltonicity

end
section
namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional

/-- Generation returns a checked closed positional proof exactly when the graph has no Hamiltonian cycle. -/
theorem generated_proof_iff (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) [DecidableRel g.edge] :
    let b := body (adjacency g) g.n
    let goal := chain b.dependencies (q canonicalNames)
    (∃ t, generate? (adjacency g) g.n=some t ∧
      t.wellFormedB=true ∧ t.dependencies=[] ∧ t.conclusion=goal ∧
      graphCheckB (dataOf g)=true ∧ contextCheckB (dataOf g) b.dependencies
        (contextWitnesses (adjacency g) g.n)=true ∧ DLDS.NaturalDeduction.Derives [] goal ∧
      DLDS.NaturalDeduction.Derives [] (chain (schemaContext (adjacency g) g.n) (q canonicalNames))) ↔ ¬HasHamiltonianCycle g := by
  constructor
  · rintro ⟨_,_,_,_,_,_,contextOK,_,_⟩
    exact (proof_check_iff g).mp contextOK
  · intro noCycle
    exact ⟨tree (adjacency g) g.n,generated_tree g noCycle,graph_proof g noCycle⟩

end DLDS.NonHamiltonicity

end
