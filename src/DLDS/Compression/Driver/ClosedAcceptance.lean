import DLDS.Compression.Driver.ScanState

 

open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.Flow.ProductionFlow
namespace DLDS.Compression


theorem initial_authorized (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true) :
    DLDS.Compression.SharingActions.authorized (initial t) = true := by
  apply List.all_eq_true.mpr
  intro entry member
  obtain ⟨port, listed, rfl⟩ := List.mem_map.mp member
  apply DLDS.Compression.SharingFamily.Preservation.and_true.mpr
  refine ⟨?_, DLDS.Flow.ProductionRows.tree_authorized t wf port⟩
  apply List.contains_iff_mem.mpr
  change placement t 0 1 port ∈ (encodeNDTreeAt t 0 1).nodes
  rw [← placement_nodes]
  exact List.mem_map.mpr ⟨port, listed, rfl⟩

theorem initial_check (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true)
    (closed : t.dependencies = []) :
    DLDS.Compression.Output.check (initial t).productionList (initial t).graph
      (DLDS.Compression.Output.certificate (initial t)) = true := by
  rw [DLDS.Compression.Output.certificate_eq]
  have domain := (DLDS.Flow.ProductionRows.tree_valid t wf closed).1
  simpa only [initial, DLDS.Compression.Output.check, DLDS.Compression.Output.kernel,
    DLDS.Flow.Certificate.check, DLDS.Flow.domain_agrees _ domain,
    DLDS.Flow.ProductionRows.check, DLDS.Flow.OnGraph.KernelCertificate.check] using
    DLDS.Flow.ProductionRows.tree_existing_certificate t wf closed


theorem initial_goal (t : DLDS.NaturalDeduction.Tree) : goalCheck t.conclusion (initial t) = true := by
  change DLDS.Flow.Goal.hasRoot t.conclusion (ndTreeToGraph t) = true
  apply (DLDS.Flow.Goal.hasRoot_iff _ _).mpr
  have root := (ndTreeToGraph_uniqueRoot t).1
  exact ⟨(encodeNDTreeAt t 0 1).root, root.1,
    by rw [root.2]; rfl, encodeNDTreeAt_root_formula t 0 1⟩


end DLDS.Compression
