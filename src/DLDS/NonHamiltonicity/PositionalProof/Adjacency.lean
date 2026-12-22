import DLDS.NonHamiltonicity.PositionalProof.OrderedGraph
import DLDS.NonHamiltonicity.PositionalProof.PositionalTree

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional
open PathGraph (Within)

theorem apply_cases_congr (i : Nat) (vs : List Nat) (a : DLDS.NaturalDeduction.Tree) (b c : Nat → DLDS.NaturalDeduction.Tree)
    (same : ∀ v∈vs, b v=c v) : applyCases i vs a b=applyCases i vs a c := by
  induction vs generalizing a with
  | nil => rfl
  | cons u us ih =>
    simp only [applyCases,same u List.mem_cons_self]
    exact ih _ (fun v hv => same v (List.mem_cons_of_mem _ hv))

theorem branch_congr (e f : Nat → Nat → Bool) (n : Nat)
    (agree : ∀ u∈vertices n, ∀ v∈vertices n, u≠v → e u v=f u v)
    (fuel : Nat) (xs : List Nat) (u : Nat) (hu : u∈vertices n) :
    branch e n fuel xs u=branch f n fuel xs u := by
  induction fuel generalizing xs u with
  | zero => rfl
  | succ fuel ih =>
    simp only [branch]
    apply congrArg (DLDS.NaturalDeduction.Tree.intro _ result)
    apply apply_cases_congr
    intro v hv
    by_cases present : v∈xs++[u]
    · simp [present]
    · have ne : u≠v := by rintro rfl; exact present (by simp)
      simp only [if_neg present,agree u hu v hv ne,ih (xs++[u]) v hv]

theorem tree_congr (e f : Nat → Nat → Bool) (n : Nat)
    (agree : ∀ u∈vertices n, ∀ v∈vertices n, u≠v → e u v=f u v) : tree e n=tree f n := by
  apply congrArg DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding.closeDependencies
  apply apply_cases_congr
  exact branch_congr e f n agree (n-1) []

theorem symmetric_edge (relation : Nat → Nat → Bool) (n u v : Nat)
    (symmetric : ∀ a∈vertices n, ∀ b∈vertices n, relation a b=relation b a)
    (hu : u∈vertices n) (hv : v∈vertices n) (ne : u≠v) :
    graphEdge relation n u v=relation u v := by
  have ub := (vertices_member n u).mp hu
  have vb := (vertices_member n v).mp hv
  apply Bool.eq_iff_iff.mpr
  simp only [graphEdge,decide_eq_true_eq,sourceEdge,source,mem_pairs]
  rw [←symmetric u hu v hv]
  rcases lt_or_gt_of_ne ne with less | less <;> simp [ub.1,ub.2,vb.1,vb.2,less,not_lt_of_gt less]

theorem undirected_tree (relation : Nat → Nat → Bool) (n : Nat)
    (symmetric : ∀ u∈vertices n, ∀ v∈vertices n, relation u v=relation v u) :
    tree (graphEdge relation n) n=tree relation n :=
  tree_congr _ _ n (fun u hu v hv ne => symmetric_edge relation n u v symmetric hu hv ne)

end DLDS.NonHamiltonicity
