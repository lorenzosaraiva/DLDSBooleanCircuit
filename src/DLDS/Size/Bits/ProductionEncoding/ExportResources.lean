import DLDS.Size.Bits.FlowExport

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Size.AuthorizedExportResources
open DLDS.Flow.ProductionRows.Export

theorem canonical_authorized (d : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (entry)
    (member : entry ∈ canonical d productionList) : DLDS.Flow.ProductionRows.authorizedB d entry.1 entry.2 = true := by
  have normalized := List.contains_iff_mem.mp (List.mem_filter.mp member).2
  simp only [DLDS.Flow.ProductionRows.Export.normalize,splitProductions,List.mem_eraseDups,List.mem_flatMap] at normalized
  obtain ⟨⟨v,p⟩,hp,h⟩ := normalized
  dsimp only at h
  split at h
  · rename_i checked
    obtain ⟨q,hq,rfl⟩ := List.mem_map.mp h
    exact atom_authorized d v p q checked hq
  · contradiction

theorem canonical_located (d : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) : Located d (canonical d productionList) := by
  intro v p member
  have h := List.mem_eraseDups.mp (List.mem_filter.mp member).1
  obtain ⟨w,hw,hk⟩ := List.mem_flatMap.mp h
  obtain ⟨k,hk,hm⟩ := List.mem_flatMap.mp hk
  obtain ⟨ss,hss,equal⟩ := List.mem_map.mp hm
  cases equal
  exact hw

theorem canonical_use (d : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (entry)
    (he : entry ∈ canonical d productionList) (u : Use Vertex) (hu : u ∈ entry.2.inputs) :
    u.edge id entry.1 ∈ d.EDGES := by
  have auth := canonical_authorized d productionList entry he
  simp only [DLDS.Flow.ProductionRows.authorizedB,Bool.and_eq_true] at auth
  exact mem_incoming_mem_edges _ _ (of_decide_eq_true (List.all_eq_true.mp auth.1.2 u hu))


end DLDS.Size.AuthorizedExportResources

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.Flow.ProductionFlow

namespace DLDS.Encoding.StoredPayload
open DLDS.Flow.ProductionRows.Export

def formulaWeight : Formula → Nat
  | .atom name => 1+name.length
  | .implication a b => 1+formulaWeight a+formulaWeight b


end DLDS.Encoding.StoredPayload

end
