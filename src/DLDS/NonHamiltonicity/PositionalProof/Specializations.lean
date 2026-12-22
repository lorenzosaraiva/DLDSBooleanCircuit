import DLDS.NonHamiltonicity.GraphProof.EmptyDistinct
import DLDS.NonHamiltonicity.PositionalProof.PositionalTree

 

section
namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

theorem path_branch (n fuel : Nat) (xs : List Nat) (v : Nat) :
    branch PathGraph.adjacent n fuel xs v = PathGraph.branch n fuel xs v := by
  induction fuel generalizing xs v with
  | zero => rfl
  | succ m ih => simp only [branch,PathGraph.branch,ih]

theorem path_tree (n : Nat) : tree PathGraph.adjacent n = PathGraph.tree n := by
  simp only [tree,body,PathGraph.tree,PathGraph.body,funext (path_branch n (n-1) [])]


theorem independent_tree (n : Nat) (size : 2 ≤ n) :
    tree (fun _ _ => false) n = EmptyGraph.tree n := by
  obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le size
  unfold tree body EmptyGraph.tree EmptyGraph.body
  congr 2
  funext u
  rw [show 2+k-1 = k+1 by omega]
  simp only [branch,EmptyGraph.branch,List.nil_append,List.length_nil,List.mem_singleton,
    Bool.false_eq_true,if_false]
  congr 2
  funext v
  split <;> simp_all

private def stripIntroductions : DLDS.NaturalDeduction.Tree → DLDS.NaturalDeduction.Tree
  | .intro _ _ child => stripIntroductions child
  | t => t

private theorem strip_close (ctx : List Formula) (t : DLDS.NaturalDeduction.Tree) :
    stripIntroductions (closeOver ctx t) = stripIntroductions t := by
  induction ctx generalizing t with
  | nil => rfl
  | cons f fs ih => simp [closeOver,stripIntroductions,ih]

theorem independent_singleton : tree (fun _ _ => false) 1 ≠ EmptyGraph.tree 1 := by
  intro eq
  have parts := congrArg stripIntroductions eq
  simp only [tree,EmptyGraph.tree,closeDependencies,strip_close] at parts
  simp [body,EmptyGraph.body,caseTree,applyCases,vertices,branch,EmptyGraph.branch,
    PathGraph.closing,obstruction,stripIntroductions] at parts

theorem independent_zero : tree (fun _ _ => false) 0 = EmptyGraph.tree 0 := rfl
end DLDS.NonHamiltonicity

end
section
namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness
theorem independent_exactly (n : Nat) :
    tree (fun _ _ => false) n=EmptyGraph.tree n ↔ n≠1 := by
  constructor
  · intro eq one
    subst n
    exact independent_singleton eq
  · intro ne
    by_cases z : n=0
    · subst n; exact independent_zero
    · exact independent_tree n (by omega)


end DLDS.NonHamiltonicity

end
