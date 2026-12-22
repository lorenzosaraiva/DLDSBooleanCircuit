import DLDS.Compression.Export.CompactFields

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.Compact

theorem graph_supported (d : Graph) (support : DLDS.Flow.PastErasure.GraphSupported d) :
    DLDS.Flow.PastErasure.GraphSupported (graphOf d) := by
  constructor
  · intro e he
    obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp he
    exact ⟨DLDS.Flow.PastErasure.vertex_mem _ _ (support.1 prior ho).1,
      DLDS.Flow.PastErasure.vertex_mem _ _ (support.1 prior ho).2⟩
  · intro a ha
    obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp ha)
    exact ⟨DLDS.Flow.PastErasure.vertex_mem _ _ (support.2 prior ho).1,
      DLDS.Flow.PastErasure.vertex_mem _ _ (support.2 prior ho).2⟩

theorem hc_graph_supported (k : Nat) : DLDS.Flow.PastErasure.GraphSupported (package k).graph :=
  graph_supported _ (hc_supported k)

theorem authorized (k : Nat) (e) (he : e ∈ (package k).productionList) :
    DLDS.Flow.ProductionRows.authorizedB (package k).graph e.1 e.2 = true :=
  DLDS.Size.AuthorizedExportResources.canonical_authorized _ _ e he

theorem located (k : Nat) : DLDS.Flow.ProductionRows.Export.Located (package k).graph (package k).productionList :=
  DLDS.Size.AuthorizedExportResources.canonical_located _ _

theorem references (k : Nat) : DLDS.Flow.PastErasure.ProductionsSupported (package k).graph (package k).productionList := by
  apply productionList_supported ⟨(package k).graph,(package k).productionList⟩ (hc_graph_supported k)
  apply List.all_eq_true.mpr
  intro e he
  exact DLDS.Compression.SharingFamily.Preservation.and_true.mpr ⟨by simpa using located k e.1 e.2 he,authorized k e he⟩


theorem projected_walk {d source word target} (walk : DLDS.Flow.AuthorizedColourWalk.Walk d source word target) :
    DLDS.Flow.AuthorizedColourWalk.Walk (graphOf d) (DLDS.Flow.PastErasure.vertex source) word (DLDS.Flow.PastErasure.vertex target) := by
  induction walk with
  | nil => exact .nil _
  | @cons e word target he tail ih =>
    exact .cons (e := DLDS.Flow.PastErasure.deduction e) (List.mem_map.mpr ⟨e,he,rfl⟩) ih

theorem realized (k : Nat) : DLDS.Compression.Ancestry.Realized (package k).graph := by
  intro a ha
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp ha)
  exact projected_walk ((DLDS.Compression.Output.execute_frame k).realized prior ho)

theorem refined_formulas (k : Nat) (f : Formula) (hf : f ∈ DLDS.Flow.RefinedEval.formulas (package k).graph) :
    f ∈ DLDS.Compression.CoherentQuotient.vocabulary (DLDS.Size.SharingFamily.tree k) := by
  simp only [DLDS.Flow.RefinedEval.formulas,mem_normalizeDep,List.mem_append,List.mem_map,List.mem_flatMap] at hf
  rcases hf with ⟨v,hv,rfl⟩ | ⟨e,he,hf⟩
  · exact formula_origin k v hv
  · rcases List.mem_cons.mp hf with rfl | hf
    · exact formula_origin k e.START ((hc_graph_supported k).1 e he).1
    · have eq := List.mem_singleton.mp hf
      subst f
      exact formula_origin k e.END ((hc_graph_supported k).1 e he).2

theorem route_dependency_support (k fuel : Nat) (v : Vertex) (hv : v ∈ (package k).graph.NODES)
    (r : _root_.DLDS.Flow.Routes.Route) (hr : r ∈ DLDS.Flow.ProductionRows.evaluate (package k).productionList (package k).graph fuel v) :
    r.1.Nodup ∧ ∀ f ∈ r.1, f ∈ DLDS.Compression.CoherentQuotient.vocabulary (DLDS.Size.SharingFamily.tree k) := by
  have source : v.FORMULA ∈ DLDS.Flow.RefinedEval.formulas (package k).graph := by
    simp only [DLDS.Flow.RefinedEval.formulas,mem_normalizeDep,List.mem_append,List.mem_map]
    exact Or.inl ⟨v,hv,rfl⟩
  have h := DLDS.Flow.ProductionRows.evaluate_represented _ _ fuel v source r hr
  exact ⟨h.1.1,fun f hf => refined_formulas k f (h.2.1 f hf)⟩

end DLDS.Flow.Compact
