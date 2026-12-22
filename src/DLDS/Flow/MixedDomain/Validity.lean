import DLDS.Flow.Certificate.Mixed
import DLDS.Compression.Rules.Fusion
import DLDS.Flow.MixedDomain.Local
import DLDS.Flow.SeedFirst.Export

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.Fusion

/-- Preserve each whole production and its full seed group. -/
def _root_.DLDS.Compression.Output.exportState (s : DLDS.Compression.Fusion.State) : DLDS.Compression.Fusion.State :=
  ⟨s.graph,_root_.DLDS.Flow.ProductionRows.authorizedEntries s.graph s.productionList⟩


end DLDS.Flow.Fusion

end
section

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness
namespace DLDS.Flow
abbrev _root_.DLDS.Flow.SeedFirstValid (productionList : DLDS.Flow.ProductionRows.ProductionEntries) := _root_.DLDS.Flow.Kernel.Valid (kernel productionList)


end DLDS.Flow

end
