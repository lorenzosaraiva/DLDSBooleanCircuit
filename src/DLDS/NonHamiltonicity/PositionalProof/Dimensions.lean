import DLDS.NonHamiltonicity.CliqueProof.Height
import DLDS.NonHamiltonicity.PositionalProof.PositionalTree

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
open CliqueIsolate (Covered bodyCatalogue formulaBlock block_in_catalogue case_tree_covered closing_covered obstruction_covered covered_dependencies covered_formulas body_catalogue_length case_height)
variable (edge : Nat → Nat → Bool)
theorem branch_covered (n fuel : Nat) (preceding : List Nat) (current : Nat)
    (dimension : preceding.length+fuel+1=n) (bounded : ∀ v ∈ preceding, v≤n)
    (hc : current≤n) : Covered (bodyCatalogue n) (branch edge n fuel preceding current) := by
  induction fuel generalizing preceding current with
  | zero =>
    apply closing_covered
    · cases preceding with
      | nil => simpa using hc.trans (Nat.le_succ n)
      | cons a l => exact (bounded a List.mem_cons_self).trans (Nat.le_succ n)
    · omega
  | succ fuel ih =>
    refine ⟨block_in_catalogue (show preceding.length+1≤n+1 by omega)
      (hc.trans (Nat.le_succ n)) (hc.trans (Nat.le_succ n)) (hc.trans (Nat.le_succ n)) (by simp [formulaBlock]),?_⟩
    apply case_tree_covered _ _ (by omega)
    intro v hv
    have vb := ((vertices_member n v).mp hv).2
    split_ifs with prior edge
    · have idx := List.idxOf_le_length (a:=v) (l:=preceding++[current])
      simp only [List.length_append,List.length_singleton] at idx
      exact obstruction_covered _ _ _ _ _ (by omega) (by omega) (by omega) (by omega)
    · exact ih (preceding++[current]) v (by simp; omega)
        (by intro x m; rcases List.mem_append.mp m with h | h; exact bounded x h
            exact (List.mem_singleton.mp h) ▸ hc) vb
    · exact obstruction_covered _ _ _ _ _ (by omega) (by omega) (by omega) (by omega)

theorem body_covered (n : Nat) (positive : 1≤n) : Covered (bodyCatalogue n) (body edge n) :=
  case_tree_covered n 1 (by omega) _ (fun v m =>
    branch_covered edge n (n-1) [] v (by simp; omega) (by simp) ((vertices_member n v).mp m).2)

theorem body_dependency_bound (n : Nat) (positive : 1≤n) :
    (body edge n).dependencies.length ≤ 7*(n+2)^4 := by
  have incl : (body edge n).dependencies.toFinset ⊆ (bodyCatalogue n).toFinset := by
    intro f mem
    exact List.mem_toFinset.mpr (covered_dependencies _ (body_covered edge n positive) (List.mem_toFinset.mp mem))
  have bound := (Finset.card_le_card incl).trans (List.toFinset_card_le _)
  simpa only [List.toFinset_card_of_nodup (DLDS.Flow.AuthorizedGeneratorClosure.dependencies_nodup _),
    body_catalogue_length] using bound

theorem vocabulary_positive (n : Nat) (positive : 1≤n) :
    (DLDS.Compression.CoherentQuotient.vocabulary (tree edge n)).card ≤ 14*(n+2)^4 := by
  let t := body edge n
  let fs := bodyCatalogue n
  have inside := DLDS.Size.SharingFamily.prefix_catalogue t.dependencies fs t
    (covered_formulas _ (body_covered edge n positive))
  have sub : DLDS.Compression.CoherentQuotient.vocabulary (tree edge n) ⊆
      (DLDS.Size.SharingFamily.prefixCatalogue t.dependencies t ++ fs).toFinset := by
    intro f mem
    obtain ⟨v,hv,rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp mem)
    exact List.mem_toFinset.mpr (inside 0 1 v hv)
  have pre (xs : List Formula) : (DLDS.Size.SharingFamily.prefixCatalogue xs t).length=xs.length := by
    induction xs <;> simp_all [DLDS.Size.SharingFamily.prefixCatalogue]
  have size := (Finset.card_le_card sub).trans (List.toFinset_card_le _)
  simp only [List.length_append,pre,fs,body_catalogue_length] at size
  have deps := body_dependency_bound edge n (by omega)
  change t.dependencies.length ≤ 7*(n+2)^4 at deps
  change (DLDS.Compression.CoherentQuotient.vocabulary (tree edge n)).card ≤ t.dependencies.length + 7*(n+2)^4 at size
  omega
theorem branch_height (n fuel : Nat) (preceding : List Nat) (current : Nat) :
    (branch edge n fuel preceding current).height ≤ 4+(n+2)*fuel := by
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

theorem body_height (n : Nat) : (body edge n).height ≤ (n+3)^2+4 := by
  have casesBound := case_height 1 n (4+(n+2)*(n-1)) _
    (fun v _ => branch_height edge n (n-1) [] v)
  have mulBound := Nat.mul_le_mul_left (n+2) (Nat.sub_le n 1)
  apply le_trans casesBound
  nlinarith

theorem height_positive (n : Nat) (positive : 1≤n) :
    (tree edge n).height ≤ 7*(n+2)^4+(n+3)^2+4 := by
  rw [tree,closeDependencies,closeOver_height]
  have depth := body_height edge n
  have deps := body_dependency_bound edge n (by omega)
  change (body edge n).height ≤ (n+3)^2+4 at depth
  change (body edge n).dependencies.length ≤ 7*(n+2)^4 at deps
  omega

/-- The positional tree on `n` vertices uses at most `14 * (n + 2)^4` distinct formulas and has height at most `7 * (n + 2)^4 + (n + 3)^2 + 4`. -/
theorem dimensions (n : Nat) :
    (DLDS.Compression.CoherentQuotient.vocabulary (tree edge n)).card ≤ 14*(n+2)^4 ∧
    (tree edge n).height ≤ 7*(n+2)^4+(n+3)^2+4 := by
  cases n with
  | zero =>
    have e : tree edge 0 = EmptyGraph.tree 0 := rfl
    rw [e]
    constructor
    · exact (EmptyGraph.tree_formulas_bound 0).trans (by decide)
    · exact (EmptyGraph.tree_height_bound 0).trans (by decide)
  | succ n => exact ⟨vocabulary_positive edge _ (by omega), height_positive edge _ (by omega)⟩
end DLDS.NonHamiltonicity
