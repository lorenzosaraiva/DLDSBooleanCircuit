import DLDS.Flow.Certificate.ContextCertificate.TreeContexts

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
open DLDS.Flow.ProductionFlow DLDS.Flow.Certificate DLDS.Size.CrossCertificate
namespace DLDS.Size.ContextCertificate

theorem original_contexts_layer (t : DLDS.NaturalDeduction.Tree) (v : Vertex) :
    ((DLDS.Size.Witness.originalContexts t v).map List.toFinset).toFinset ⊆
      formulaContexts t v.LEVEL v.FORMULA := by
  intro dep hd
  obtain ⟨d,hdep,rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp hd)
  obtain ⟨p,level,formula,eq⟩ := original_context_occurrence t v d hdep
  rw [placement_depth,zero_add] at level
  rw [placement_formula] at formula
  rw [eq,← level,← formula]
  exact context_in_formula_layer t p

theorem original_contexts_width (t : DLDS.NaturalDeduction.Tree) (v : Vertex) :
    ((DLDS.Size.Witness.originalContexts t v).map List.toFinset).toFinset.card ≤ _root_.DLDS.Size.contextWidth t := by
  by_cases empty : DLDS.Size.Witness.originalContexts t v = []
  · simp [empty]
  · obtain ⟨d,hd⟩ := List.exists_mem_of_ne_nil _ empty
    obtain ⟨p,level,formula,_⟩ := original_context_occurrence t v d hd
    have bound := occurrence_width t p
    rw [placement_depth,zero_add] at level
    rw [placement_formula] at formula
    rw [level,formula] at bound
    exact (Finset.card_le_card (original_contexts_layer t v)).trans bound


end DLDS.Size.ContextCertificate
