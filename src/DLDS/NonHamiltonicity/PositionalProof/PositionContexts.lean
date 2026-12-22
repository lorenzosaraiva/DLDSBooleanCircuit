import DLDS.NonHamiltonicity.GraphProof.EmptyDistinct
import DLDS.NonHamiltonicity.PositionalProof.PathLayers

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Size.CrossCertificate
open CliqueIsolate (repeatFormula branch_dependencies)
variable (edge : Nat → Nat → Bool)

/-- Read the two positions and the repeated vertex from an obstruction hypothesis. -/
theorem obstruction_tag {i j v a u b z : Nat}
    (seen : repeatFormula i j v ∈ (obstruction a u b z).dependencies) :
    i=a ∧ j=b ∧ v=u ∧ v=z := by
  simp only [obstruction,DLDS.NaturalDeduction.Tree.dependencies,List.mem_eraseDups,List.mem_append,List.mem_singleton] at seen
  rcases seen with h | h
  · simp only [repeatFormula,Formula.implication.injEq,position_eq_position] at h
    tauto
  · cases h

theorem future_tag (n fuel : Nat) (xs : List Nat) (current i j v : Nat)
    (size : xs.length+fuel+1=n) (seen : repeatFormula i j v ∈ (branch edge n fuel xs current).dependencies) :
    xs.length+1 < j := by
  induction fuel generalizing xs current with
  | zero =>
    simp only [branch,PathGraph.closing,obstruction,DLDS.NaturalDeduction.Tree.dependencies,List.mem_eraseDups,List.mem_filter,
      List.mem_append,List.mem_singleton] at seen
    rcases seen.1 with (h | h) | (h | h)
    · have tag := (obstruction_tag (i:=i) (j:=j) (v:=v) (a:=n) (u:=current) (b:=n+1)
          (z:=xs.headD current) (by simp [obstruction,DLDS.NaturalDeduction.Tree.dependencies,h]))
      omega
    · cases h
    · exact Formula.noConfusion (Formula.implication.inj h).2
    · cases h
  | succ fuel ih =>
    simp only [branch,DLDS.NaturalDeduction.Tree.dependencies,List.mem_eraseDups,List.mem_filter] at seen
    rcases caseTree_dependencies _ _ _ _ seen.1 with eq | eq | ⟨z,hz,sub⟩
    · exact False.elim (position_imp_ne_choices _ _ _ _ _ eq)
    · cases eq
    · split_ifs at sub
      · have tag := obstruction_tag sub
        omega
      · have later := ih (xs++[current]) z (by simp; omega) sub
        simp only [List.length_append,List.length_singleton] at later
        omega
      · have tag := obstruction_tag sub
        omega

def orderContext (n : Nat) (xs : List Nat) :=
  (splitAtHistory edge n (n-1-xs.length) xs).dependencies.toFinset

theorem tagged_position {n : Nat} {xs : List Nat} (small : xs.length<n)
    {v : Nat} (hv : v∈xs) (listed : v∈vertices n) (i : Nat) :
    repeatFormula i (xs.length+1) v ∈ orderContext edge n xs ↔ i=xs.idxOf v+1 := by
  let b := fun z => if z∈xs then obstruction (xs.idxOf z+1) z (xs.length+1) z
    else if xs.isEmpty || edge (xs.getLastD 0) z then branch edge n (n-1-xs.length) xs z
    else obstruction xs.length (xs.getLastD 0) (xs.length+1) z
  change _ ∈ (caseTree (xs.length+1) (vertices n) b).dependencies.toFinset ↔ _
  rw [List.mem_toFinset]
  constructor
  · intro mem
    rcases caseTree_dependencies _ _ _ _ mem with eq | eq | ⟨z,hz,sub⟩
    · exact False.elim (position_imp_ne_choices _ _ _ _ _ eq)
    · cases eq
    · dsimp only [b] at sub
      split_ifs at sub with prior allowed
      · obtain ⟨ei,_,_,rfl⟩ := obstruction_tag sub
        exact ei
      · have later := future_tag edge n (n-1-xs.length) xs z i (xs.length+1) v (by omega) sub
        omega
      · obtain ⟨_,_,_,rfl⟩ := obstruction_tag sub
        contradiction
  · rintro rfl
    apply branch_dependencies (v:=v) listed
    simp [b,hv,obstruction,DLDS.NaturalDeduction.Tree.dependencies,repeatFormula]

end DLDS.NonHamiltonicity
