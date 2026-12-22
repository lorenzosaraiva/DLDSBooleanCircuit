import DLDS.Flow.Certificate.OccurrenceCoverage.OwnerTransport
import DLDS.Flow.Certificate.OccurrenceCoverage.Productions
import DLDS.NonHamiltonicity.CliqueProof.PermutationLayers

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Compression.HorizontalCompressionInput
open DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.AuthorizedPlacement DLDS.Size.CrossCertificate DLDS.Flow.CertificatePlacement DLDS.Flow.Certificate DLDS.Size.ContextCertificate
namespace DLDS.Flow.OccurrenceCoverage


def hypothesisFormulas : DLDS.NaturalDeduction.Tree → Finset Formula
  | .hyp a => {a}
  | .intro _ _ u => hypothesisFormulas u
  | .elim _ _ u v => hypothesisFormulas u ∪ hypothesisFormulas v

theorem leaf_of_member {t : DLDS.NaturalDeduction.Tree} {a : Formula} (mem : a ∈ hypothesisFormulas t) :
    ∃ p : Ports t, (treeSpec t).formula p=a ∧ (treeSpec t).rule p=.hyp [.plain] := by
  induction t with
  | hyp f =>
    have := Finset.mem_singleton.mp mem
    exact ⟨PUnit.unit,this.symm,rfl⟩
  | intro f g u ih =>
    obtain ⟨p,key,rule⟩ := ih mem
    exact ⟨some p,key,by simp [treeSpec,rule,Rule.map,Seed.map]⟩
  | elim f g u v left right =>
    rcases Finset.mem_union.mp mem with m|m
    · obtain ⟨p,key,rule⟩ := left m
      exact ⟨some (.inl p),key,by simp [treeSpec,rule,Rule.map,Seed.map]⟩
    · obtain ⟨p,key,rule⟩ := right m
      exact ⟨some (.inr p),key,by simp [treeSpec,rule,Rule.map,Seed.map]⟩

theorem dependencies_in_leaves (t : DLDS.NaturalDeduction.Tree) : t.dependencies.toFinset ⊆ hypothesisFormulas t := by
  intro a h
  induction t with
  | hyp f => simpa [hypothesisFormulas,DLDS.NaturalDeduction.Tree.dependencies] using h
  | intro f g u ih =>
    apply ih
    exact List.mem_toFinset.mpr (List.mem_filter.mp (List.mem_eraseDups.mp (List.mem_toFinset.mp h))).1
  | elim f g u v left right =>
    rcases List.mem_append.mp (List.mem_eraseDups.mp (List.mem_toFinset.mp h)) with m|m
    · exact Finset.mem_union_left _ (left (List.mem_toFinset.mpr m))
    · exact Finset.mem_union_right _ (right (List.mem_toFinset.mpr m))

theorem subtree_leaves (t : DLDS.NaturalDeduction.Tree) (p : Ports t) :
    hypothesisFormulas (DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.subtree t p) ⊆ hypothesisFormulas t := by
  induction t with
  | hyp f => exact fun _ h => h
  | intro f g u ih =>
    cases p with
    | none => exact fun _ h => h
    | some p => exact ih p
  | elim f g u v left right =>
    cases p with
    | none => exact fun _ h => h
    | some p =>
      cases p with
      | inl p => exact (left p).trans Finset.subset_union_left
      | inr p => exact (right p).trans Finset.subset_union_right

theorem context_in_leaves (t : DLDS.NaturalDeduction.Tree) (p : Ports t) :
    (DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.context t p).toFinset ⊆ hypothesisFormulas t := by
  unfold DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.context
  rw [normalize_set]
  exact (dependencies_in_leaves _).trans (subtree_leaves t p)


end DLDS.Flow.OccurrenceCoverage

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Size.CrossCertificate DLDS.Flow.CertificatePlacement
open DLDS.NonHamiltonicity.GraphProof DLDS.NonHamiltonicity.GraphProof.CliqueIsolate
namespace DLDS.Flow.OccurrenceCoverage
theorem prescribed_index {k i v : Nat} (hi : i<k) (hv : v∈vertices k) :
    ∃ xs : List Nat, xs.Perm (vertices k) ∧ xs.idxOf v=i := by
  let rest := (vertices k).erase v
  have length : rest.length=k-1 := by simp [rest,List.length_erase_of_mem hv,vertices_length]
  have absent : v∉rest.take i := fun h => ((vertices_nodup k).not_mem_erase) (List.mem_of_mem_take h)
  refine ⟨rest.take i ++ v :: rest.drop i,?_,?_⟩
  · apply List.perm_middle.trans
    rw [List.take_append_drop]
    exact (List.perm_cons_erase hv).symm
  · rw [List.idxOf_append_of_notMem absent]
    simp [length,Nat.min_eq_left (show i≤k-1 by omega)]


end DLDS.Flow.OccurrenceCoverage

end
