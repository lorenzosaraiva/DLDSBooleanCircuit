import DLDS.Flow.Certificate.CrossCertificate.ContextBound
import DLDS.Flow.Certificate.CrossCertificate.FilterBounds
import DLDS.Flow.OccurrenceCover.ContractionState

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Size.CrossCertificate DLDS.Flow.Certificate
namespace DLDS.Flow.CertificatePlacement

/-- First place the port in the original encoding; look up its current owner by number or past. -/
def owner (t : DLDS.NaturalDeduction.Tree) (s : DLDS.Compression.Fusion.State) (p : Ports t) : Vertex :=
  DLDS.Flow.AuthorizedZone.locate s.graph (placement t 0 1 p)


end DLDS.Flow.CertificatePlacement

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Size.CrossCertificate DLDS.Flow.Certificate
namespace DLDS.Flow.CertificatePlacement


end DLDS.Flow.CertificatePlacement

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Size.CrossCertificate DLDS.Flow.Certificate
open DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Flow.CertificatePlacement


theorem input_listed (t : DLDS.NaturalDeduction.Tree) (p : Ports t) : placement t 0 1 p ∈ (ndTreeToGraph t).NODES := by
  change _ ∈ (encodeNDTreeAt t 0 1).nodes
  rw [← placement_nodes]; exact List.mem_map.mpr ⟨p,ports_complete t p,rfl⟩


end DLDS.Flow.CertificatePlacement

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Size.CrossCertificate DLDS.Flow.Certificate
open DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Flow.CertificatePlacement


end DLDS.Flow.CertificatePlacement

end
