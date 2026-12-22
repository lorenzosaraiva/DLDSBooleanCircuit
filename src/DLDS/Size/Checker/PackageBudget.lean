import DLDS.Size.Checker.EncodedFields

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Encoding.BitCost DLDS.Size.CrossCertificate
namespace DLDS.Size.CompactProof


theorem route_fields (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (dom : _root_.DLDS.Flow.WellFormed d) (fuel : Nat)
    (v : Vertex) (hv : v ∈ d.NODES) (r : _root_.DLDS.Flow.Routes.Route) (hr : r ∈ DLDS.Flow.ProductionRows.evaluate productionList d fuel v) :
    CanonicalDep r.1 ∧ r.1 ⊆ d.NODES.map Vertex.FORMULA ∧ DLDS.Flow.FlowSize.ResidualAllowed d r.2 := by
  obtain ⟨canon,sup,res⟩ := DLDS.Flow.ProductionRows.evaluate_basis_represented productionList d fuel v r hr
  refine ⟨canon,?_,res⟩
  intro f hf
  have bound := sup f hf
  rw [DLDS.Flow.GridToken.basis_same_on_nodes d v hv] at bound
  simp only [DLDS.Flow.RefinedEval.formulas,mem_normalizeDep,List.mem_append,List.mem_flatMap] at bound
  rcases bound with h | ⟨e,he,h⟩
  · exact h
  · have att := DLDS.Flow.domain_endpoints d dom e he
    rcases List.mem_cons.mp h with rfl|other
    · exact List.mem_map.mpr ⟨_,att.1,rfl⟩
    · obtain rfl := List.mem_singleton.mp other
      exact List.mem_map.mpr ⟨_,att.2,rfl⟩


end DLDS.Size.CompactProof
