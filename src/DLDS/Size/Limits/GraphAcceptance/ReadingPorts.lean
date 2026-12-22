import DLDS.Flow.Routes.ProductionFlow
import DLDS.Flow.Readings.Checker.Readings.TreeStructure

 

section
namespace DLDS.Flow.DerivedProductions.Disjunction.Strict
open DLDS.Flow.Semantic DLDS.Flow.Routes
def _root_.DLDS.Flow.OnGraph.SourcesMarked (g : Graph) := ∀v∈g.NODES,predsOf g v=[] → v.HYPOTHESIS=true
set_option cbv.warning false
end DLDS.Flow.DerivedProductions.Disjunction.Strict

end
section
namespace DLDS.Flow.DerivedProductions
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
def portOf (e : Deduction) : Use Vertex := ⟨e.START,e.COLOUR,e.DEPENDENCY⟩

end DLDS.Flow.DerivedProductions

end
section
namespace DLDS.Flow.DerivedProductions
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ReadingTrees
open DLDS.Flow.OnGraph (SourcesMarked)

end DLDS.Flow.DerivedProductions

end
