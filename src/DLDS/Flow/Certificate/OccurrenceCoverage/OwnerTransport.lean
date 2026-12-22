import DLDS.Flow.Certificate.ContextCertificate.OriginalKeep
import DLDS.Flow.Certificate.OccurrenceCoverage.Ownership


section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Compression.HorizontalCompressionInput
open DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.AuthorizedPlacement DLDS.Size.CrossCertificate DLDS.Flow.CertificatePlacement
namespace DLDS.Flow.OccurrenceCoverage


end DLDS.Flow.OccurrenceCoverage

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Compression.HorizontalCompressionInput
open DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Size.CrossCertificate DLDS.Flow.CertificatePlacement DLDS.Flow.Certificate
namespace DLDS.Flow.OccurrenceCoverage


section
variable (t : DLDS.NaturalDeduction.Tree) (s : State) (u v : Vertex) (l r : Deduction)


end
end DLDS.Flow.OccurrenceCoverage

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Compression.HorizontalCompressionInput
open DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Size.CrossCertificate DLDS.Flow.CertificatePlacement DLDS.Flow.Certificate DLDS.Size.ContextCertificate
namespace DLDS.Flow.OccurrenceCoverage
def recordedContexts (c : _root_.DLDS.Flow.Certificate) : Finset (Finset Formula) :=
  dependencySets (c.rows.flatMap Prod.snd)

theorem recorded_le_routes (c : _root_.DLDS.Flow.Certificate) : (recordedContexts c).card ≤ _root_.DLDS.Size.routeCount c := by
  simpa only [List.length_flatMap,_root_.DLDS.Size.routeCount,Function.comp_def] using
    dependency_count_le_length (c.rows.flatMap Prod.snd)

theorem stored_context_recorded {c : _root_.DLDS.Flow.Certificate} {v : Vertex} {a : Finset Formula}
    (found : a ∈ dependencySets (_root_.DLDS.Flow.Certificate.row c v)) : a ∈ recordedContexts c := by
  obtain ⟨r,hr,rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp found)
  obtain ⟨row,m,_,has⟩ := stored_member_row c v r hr
  exact List.mem_toFinset.mpr (List.mem_map.mpr ⟨r,List.mem_flatMap.mpr ⟨row,m,has⟩,rfl⟩)


end DLDS.Flow.OccurrenceCoverage

end
