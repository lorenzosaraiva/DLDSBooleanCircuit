import DLDS.Compression.Driver.ClosedAcceptance
import DLDS.Instances.ProofTrees
import DLDS.Instances.K2_K1.ProofTree
import DLDS.Instances.P3_K1.ProofTree
import DLDS.Instances.TwoK2.ProofTree


section
 
open Lean DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness
namespace Registered
set_option maxRecDepth 1000000
set_option maxHeartbeats 0

def _root_.DLDS.Instances.Paw.plain : List DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding.PlainNode :=
  DLDS.Instances.Paw.graph.NODES.map fun v =>
    ⟨v.NUMBER, v.FORMULA,
      (DLDS.Instances.Paw.graph.EDGES.filter fun e => e.END == v).map fun e => e.START.NUMBER⟩

def _root_.DLDS.Instances.Paw.imported := DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding.importPlainTree DLDS.Instances.Paw.plain

def _root_.DLDS.Instances.Paw.tree : DLDS.NaturalDeduction.Tree := match DLDS.Instances.Paw.imported with
  | .ok i => i.body
  | .error _ => .hyp (.atom "PAW_IMPORT_ERROR")


end Registered

end
section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional
namespace DLDS.Instances.E3.Guarded
set_option maxRecDepth 1000000
set_option maxHeartbeats 0


theorem source_checked : graphCheckB DLDS.Instances.E3.sourceData = true := by native_decide

theorem formed : DLDS.Instances.E3.tree.wellFormedB = true := by native_decide
theorem closed : DLDS.Instances.E3.tree.dependencies = [] := by native_decide
theorem goal_eq : DLDS.Instances.E3.tree.conclusion = chain DLDS.Instances.E3.context (q canonicalNames) := by native_decide


end DLDS.Instances.E3.Guarded

end
section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional
namespace DLDS.Instances.E4.Guarded
set_option maxRecDepth 1000000
set_option maxHeartbeats 0


theorem source_checked : graphCheckB DLDS.Instances.E4.sourceData = true := by native_decide

theorem formed : DLDS.Instances.E4.tree.wellFormedB = true := by native_decide
theorem closed : DLDS.Instances.E4.tree.dependencies = [] := by native_decide
theorem goal_eq : DLDS.Instances.E4.tree.conclusion = chain DLDS.Instances.E4.context (q canonicalNames) := by native_decide


end DLDS.Instances.E4.Guarded

end
section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional
namespace DLDS.Instances.K2_2K1.Guarded
set_option maxRecDepth 1000000
set_option maxHeartbeats 0


theorem source_checked : graphCheckB DLDS.Instances.K2_2K1.sourceData = true := by native_decide

theorem formed : DLDS.Instances.K2_2K1.tree.wellFormedB = true := by native_decide
theorem closed : DLDS.Instances.K2_2K1.tree.dependencies = [] := by native_decide
theorem goal_eq : DLDS.Instances.K2_2K1.tree.conclusion = chain DLDS.Instances.K2_2K1.context (q canonicalNames) := by native_decide


end DLDS.Instances.K2_2K1.Guarded

end
section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional
namespace DLDS.Instances.K2_K1.Guarded
set_option maxRecDepth 1000000
set_option maxHeartbeats 0


theorem source_checked : graphCheckB DLDS.Instances.K2_K1.sourceData = true := by native_decide

theorem formed : DLDS.Instances.K2_K1.tree.wellFormedB = true := by native_decide
theorem closed : DLDS.Instances.K2_K1.tree.dependencies = [] := by native_decide
theorem goal_eq : DLDS.Instances.K2_K1.tree.conclusion = chain DLDS.Instances.K2_K1.context (q canonicalNames) := by native_decide


end DLDS.Instances.K2_K1.Guarded

end
section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional
namespace DLDS.Instances.K3_K1.Guarded
set_option maxRecDepth 1000000
set_option maxHeartbeats 0


theorem source_checked : graphCheckB DLDS.Instances.K3_K1.sourceData = true := by native_decide

theorem formed : DLDS.Instances.K3_K1.tree.wellFormedB = true := by native_decide
theorem closed : DLDS.Instances.K3_K1.tree.dependencies = [] := by native_decide
theorem goal_eq : DLDS.Instances.K3_K1.tree.conclusion = chain DLDS.Instances.K3_K1.context (q canonicalNames) := by native_decide


end DLDS.Instances.K3_K1.Guarded

end
section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional
namespace DLDS.Instances.P3.Guarded
set_option maxRecDepth 1000000
set_option maxHeartbeats 0


theorem source_checked : graphCheckB DLDS.Instances.P3.sourceData = true := by native_decide

theorem formed : DLDS.Instances.P3.tree.wellFormedB = true := by native_decide
theorem closed : DLDS.Instances.P3.tree.dependencies = [] := by native_decide
theorem goal_eq : DLDS.Instances.P3.tree.conclusion = chain DLDS.Instances.P3.context (q canonicalNames) := by native_decide


end DLDS.Instances.P3.Guarded

end
section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional
namespace DLDS.Instances.P3_K1.Guarded
set_option maxRecDepth 1000000
set_option maxHeartbeats 0


theorem source_checked : graphCheckB DLDS.Instances.P3_K1.sourceData = true := by native_decide

theorem formed : DLDS.Instances.P3_K1.tree.wellFormedB = true := by native_decide
theorem closed : DLDS.Instances.P3_K1.tree.dependencies = [] := by native_decide
theorem goal_eq : DLDS.Instances.P3_K1.tree.conclusion = chain DLDS.Instances.P3_K1.context (q canonicalNames) := by native_decide


end DLDS.Instances.P3_K1.Guarded

end
section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional
namespace DLDS.Instances.P4.Guarded
set_option maxRecDepth 1000000
set_option maxHeartbeats 0


theorem source_checked : graphCheckB DLDS.Instances.P4.sourceData = true := by native_decide

theorem formed : DLDS.Instances.P4.tree.wellFormedB = true := by native_decide
theorem closed : DLDS.Instances.P4.tree.dependencies = [] := by native_decide
theorem goal_eq : DLDS.Instances.P4.tree.conclusion = chain DLDS.Instances.P4.context (q canonicalNames) := by native_decide


end DLDS.Instances.P4.Guarded

end
section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional
namespace DLDS.Instances.Paw.Guarded
set_option maxRecDepth 1000000
set_option maxHeartbeats 0


theorem source_checked : graphCheckB DLDS.Instances.Paw.sourceData = true := by native_decide

theorem formed : DLDS.Instances.Paw.tree.wellFormedB = true := by native_decide
theorem closed : DLDS.Instances.Paw.tree.dependencies = [] := by native_decide
theorem goal_eq : DLDS.Instances.Paw.tree.conclusion = chain DLDS.Instances.Paw.context (q canonicalNames) := by native_decide


end DLDS.Instances.Paw.Guarded

end
section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional
namespace DLDS.Instances.Star.Guarded
set_option maxRecDepth 1000000
set_option maxHeartbeats 0


theorem source_checked : graphCheckB DLDS.Instances.Star.sourceData = true := by native_decide

theorem formed : DLDS.Instances.Star.tree.wellFormedB = true := by native_decide
theorem closed : DLDS.Instances.Star.tree.dependencies = [] := by native_decide
theorem goal_eq : DLDS.Instances.Star.tree.conclusion = chain DLDS.Instances.Star.context (q canonicalNames) := by native_decide


end DLDS.Instances.Star.Guarded

end
section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional
namespace DLDS.Instances.TwoK2.Guarded
set_option maxRecDepth 1000000
set_option maxHeartbeats 0


theorem source_checked : graphCheckB DLDS.Instances.TwoK2.sourceData = true := by native_decide

theorem formed : DLDS.Instances.TwoK2.tree.wellFormedB = true := by native_decide
theorem closed : DLDS.Instances.TwoK2.tree.dependencies = [] := by native_decide
theorem goal_eq : DLDS.Instances.TwoK2.tree.conclusion = chain DLDS.Instances.TwoK2.context (q canonicalNames) := by native_decide


end DLDS.Instances.TwoK2.Guarded

end
