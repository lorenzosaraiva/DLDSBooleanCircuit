import Mathlib.Data.Vector.Defs
import DLDS.Flow.Routes.RouteFlow.Model

 

section
namespace DLDS.Flow.RefinedEval

def formulas (d : Graph) : List Formula :=
  _root_.DLDS.Flow.normalizeDep (d.NODES.map (·.FORMULA) ++
    d.EDGES.flatMap fun edge => [edge.START.FORMULA, edge.END.FORMULA])


end DLDS.Flow.RefinedEval

end
section
open DLDS.Flow.Routes

namespace DLDS.Flow.KeyedEval

abbrev Vector (d : Graph) := List.Vector Bool (DLDS.Flow.RefinedEval.formulas d).length

def decode (d : Graph) (vector : Vector d) : Dep :=
  (DLDS.Flow.RefinedEval.formulas d |>.zip vector.toList).filterMap fun (formula, bit) =>
    if bit then some formula else none


end DLDS.Flow.KeyedEval

end
