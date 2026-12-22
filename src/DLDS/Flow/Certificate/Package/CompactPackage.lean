import DLDS.Flow.Certificate.Package.CertificateRoutes
import DLDS.Flow.Certificate.Package.RouteAlphabet
import DLDS.Flow.Certificate.Package.SharingPackage


section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Encoding.BitCost DLDS.Size.CrossCertificate
namespace DLDS.Size.CompactProof
/-- Export an arbitrary supplied graph and table, with deduplication of both projected record lists. -/
def compactPackage (p : DLDS.ReceiverPackage) : DLDS.ReceiverPackage :=
  let d := DLDS.Flow.Compact.graphOf p.graph
  let g := Graph.dlds d.NODES d.EDGES.eraseDups d.PATHS
  DLDS.Compression.Output.packageOf ⟨g,DLDS.Flow.ProductionRows.Export.canonical g (DLDS.Flow.Compact.exactProductions p.productionList)⟩


end DLDS.Size.CompactProof

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Size.CrossCertificate
namespace DLDS.Size.CompactProof


end DLDS.Size.CompactProof

end
