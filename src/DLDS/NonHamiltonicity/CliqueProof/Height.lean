import DLDS.NonHamiltonicity.CliqueProof.FormulaCatalogue

 

namespace DLDS.NonHamiltonicity.GraphProof.CliqueIsolate
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

theorem case_spine_height (i : Nat) (vs : List Nat) (a : DLDS.NaturalDeduction.Tree) (b : Nat → DLDS.NaturalDeduction.Tree)
    (bound : Nat) (children : ∀ v ∈ vs, (b v).height≤bound) :
    (applyCases i vs a b).height ≤ max a.height bound + vs.length+1 := by
  induction vs generalizing a with
  | nil => simp [applyCases,DLDS.NaturalDeduction.Tree.height]
  | cons v vs ih =>
    have step := ih (.elim (position i v >> result) (choices i vs) a (b v))
      (fun w hw => children w (List.mem_cons_of_mem _ hw))
    have child := children v List.mem_cons_self
    simp only [DLDS.NaturalDeduction.Tree.height] at step
    simp only [applyCases,List.length_cons]
    omega

theorem case_height (i n bound : Nat) (b : Nat → DLDS.NaturalDeduction.Tree)
    (children : ∀ v ∈ vertices n, (b v).height≤bound) :
    (caseTree i (vertices n) b).height ≤ bound+n+1 := by
  simpa [caseTree,DLDS.NaturalDeduction.Tree.height,vertices_length] using
    case_spine_height i (vertices n) (.hyp (choices i (vertices n))) b bound children

theorem branch_height (n fuel : Nat) (preceding : List Nat) (current : Nat) :
    (branch n fuel preceding current).height ≤ 4+(n+2)*fuel := by
  induction fuel generalizing preceding current with
  | zero => simp [branch,PathGraph.closing,obstruction,DLDS.NaturalDeduction.Tree.height]
  | succ fuel ih =>
    rw [branch,DLDS.NaturalDeduction.Tree.height]
    apply Nat.le_trans (Nat.add_le_add_right (case_height _ n (4+(n+2)*fuel) _ ?_) 1)
    · rw [Nat.mul_succ]; omega
    · intro v _
      split_ifs
      · simp [obstruction,DLDS.NaturalDeduction.Tree.height]; omega
      · exact ih _ _
      · simp [obstruction,DLDS.NaturalDeduction.Tree.height]; omega

theorem body_height (n : Nat) : (body n).height ≤ (n+3)^2+4 := by
  have casesBound := case_height 1 n (4+(n+2)*(n-1)) _
    (fun v _ => branch_height n (n-1) [] v)
  have mulBound := Nat.mul_le_mul_left (n+2) (Nat.sub_le n 1)
  apply le_trans casesBound
  nlinarith

theorem height_bound (k : Nat) :
    (tree k).height ≤ 7*(k+3)^4+(k+4)^2+4 := by
  rw [tree,closeDependencies,closeOver_height]
  have depth := body_height (k+1)
  have deps := body_dependency_bound (k+1) (by omega)
  change (body (k+1)).height ≤ (k+4)^2+4 at depth
  change (body (k+1)).dependencies.length ≤ 7*(k+3)^4 at deps
  omega
end DLDS.NonHamiltonicity.GraphProof.CliqueIsolate
