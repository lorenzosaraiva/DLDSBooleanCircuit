import DLDS.Flow.Receiver.PriorityVerification
import DLDS.Size.Limits.GraphAcceptance.ReadingPorts


namespace DLDS.Flow.DerivedProductions
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.DerivedProductions DLDS.Flow.ProductionRows
set_option autoImplicit false
set_option maxHeartbeats 1500000
def introductionRules (v : Vertex) (e : Deduction) : List Production :=
  match v.FORMULA with
  | .implication a b => if e.START.FORMULA == b then [.intro a (portOf e) []] else []
  | _ => []


end DLDS.Flow.DerivedProductions
