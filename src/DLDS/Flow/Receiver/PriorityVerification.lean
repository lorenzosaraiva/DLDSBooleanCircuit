import DLDS.Encoding.PackageBits

 

namespace DLDS.Flow.Goal

def hasRoot (a : Formula) (d : Graph) : Bool :=
  d.NODES.any fun v => (Graph.neighborhood.outgoing v d).isEmpty && decide (v.FORMULA = a)


theorem hasRoot_iff (a : Formula) (d : Graph) : hasRoot a d = true ↔
    ∃ v ∈ d.NODES, (Graph.neighborhood.outgoing v d).isEmpty = true ∧ v.FORMULA = a := by
  simp only [hasRoot,List.any_eq_true,Bool.and_eq_true,decide_eq_true_eq]


end DLDS.Flow.Goal

 

 
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness

namespace DLDS
abbrev ReceiverPackage := DLDS.Package
/-- The production list used to determine the flow rules for a graph. -/
abbrev Flow.ProductionList := DLDS.Flow.ProductionRows.ProductionEntries
abbrev Bits := DLDS.Encoding.BitCost.Bits


namespace Grid
end Grid

namespace Readings
end Readings

namespace Encoding
abbrev encode := DLDS.Encoding.BitCost.package.encode
abbrev decode := DLDS.Encoding.BitCost.package.decode
export DLDS.Encoding.BitCost (package_roundtrip package_length)
end Encoding


abbrev hasGoal := DLDS.Flow.Goal.hasRoot


end DLDS
