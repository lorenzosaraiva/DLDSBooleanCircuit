import Mathlib.Data.Finset.Dedup
import DLDS.Compression.Input.TreeEncoding
import DLDS.Flow.Routes.RouteFlow.Model

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness
open DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Compression.CoherentQuotient

def vocabulary (t : DLDS.NaturalDeduction.Tree) : Finset Formula := ((ndTreeToGraph t).NODES.map Vertex.FORMULA).toFinset


theorem dependencies_supported (t : DLDS.NaturalDeduction.Tree) (l next : Nat) (f : Formula) (hf : f∈t.dependencies) :
    ∃ v∈(encodeNDTreeAt t l next).nodes, v.FORMULA=f := by
  induction t generalizing l next with
  | hyp a =>
    have eq : f=a := List.mem_singleton.mp hf
    subst f
    exact ⟨node next l a true false [],by simp [encodeNDTreeAt],rfl⟩
  | intro a b t ih =>
    have sub : f∈t.dependencies := (List.mem_filter.mp (List.mem_eraseDups.mp hf)).1
    obtain ⟨v,hv,eq⟩ := ih (l+1) (next+1) sub
    exact ⟨v,List.mem_cons_of_mem _ hv,eq⟩
  | elim a b t u iht ihu =>
    rcases List.mem_append.mp (List.mem_eraseDups.mp hf) with ht | hu
    · obtain ⟨v,hv,eq⟩ := iht (l+1) (next+1) ht
      exact ⟨v,List.mem_cons_of_mem _ (List.mem_append_left _ hv),eq⟩
    · obtain ⟨v,hv,eq⟩ := ihu (l+1) (encodeNDTreeAt t (l+1) (next+1)).next hu
      exact ⟨v,List.mem_cons_of_mem _ (List.mem_append_right _ hv),eq⟩

theorem original_label_support (t : DLDS.NaturalDeduction.Tree) (l next : Nat) :
    ∀ e∈(encodeNDTreeAt t l next).edges,
      e.DEPENDENCY.Nodup ∧ ∀ f∈e.DEPENDENCY, ∃ v∈(encodeNDTreeAt t l next).nodes, v.FORMULA=f := by
  induction t generalizing l next with
  | hyp a => simp [encodeNDTreeAt]
  | intro a b t ih =>
    intro e he
    simp only [encodeNDTreeAt,List.mem_cons] at he
    rcases he with rfl | he
    · refine ⟨(normalizeDep_canonical _).1,?_⟩
      intro f hf
      obtain ⟨v,hv,eq⟩ := dependencies_supported t (l+1) (next+1) f (mem_normalizeDep.mp hf)
      exact ⟨v,List.mem_cons_of_mem _ hv,eq⟩
    · have h := ih (l+1) (next+1) e he
      refine ⟨h.1,?_⟩
      intro f hf; obtain ⟨v,hv,eq⟩ := h.2 f hf
      exact ⟨v,List.mem_cons_of_mem _ hv,eq⟩
  | elim a b t u iht ihu =>
    intro e he
    simp only [encodeNDTreeAt,List.mem_cons,List.mem_append] at he
    rcases he with rfl | rfl | he | he
    · refine ⟨(normalizeDep_canonical _).1,?_⟩
      intro f hf
      obtain ⟨v,hv,eq⟩ := dependencies_supported t (l+1) (next+1) f (mem_normalizeDep.mp hf)
      exact ⟨v,List.mem_cons_of_mem _ (List.mem_append_left _ hv),eq⟩
    · refine ⟨(normalizeDep_canonical _).1,?_⟩
      intro f hf
      obtain ⟨v,hv,eq⟩ := dependencies_supported u (l+1) (encodeNDTreeAt t (l+1) (next+1)).next f (mem_normalizeDep.mp hf)
      exact ⟨v,List.mem_cons_of_mem _ (List.mem_append_right _ hv),eq⟩
    · have h := iht (l+1) (next+1) e he
      refine ⟨h.1,?_⟩
      intro f hf; obtain ⟨v,hv,eq⟩ := h.2 f hf
      exact ⟨v,List.mem_cons_of_mem _ (List.mem_append_left _ hv),eq⟩
    · have h := ihu (l+1) (encodeNDTreeAt t (l+1) (next+1)).next e he
      refine ⟨h.1,?_⟩
      intro f hf; obtain ⟨v,hv,eq⟩ := h.2 f hf
      exact ⟨v,List.mem_cons_of_mem _ (List.mem_append_right _ hv),eq⟩


end DLDS.Compression.CoherentQuotient
