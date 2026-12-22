import Lean.CoreM
import DLDS.Compression.Rules.MUE

 

section
namespace DLDS.Compression.InputTree
set_option maxHeartbeats 2000000


end DLDS.Compression.InputTree

end
section
namespace DLDS.Compression.FirstStep
set_option maxHeartbeats 2000000


theorem outgoing_source (d : Graph) (u : Vertex) (left : Deduction)
    (h : _root_.DLDS.Compression.MixedEliminationContraction.outgoing d u = [left]) : left ∈ d.EDGES ∧ left.START = u := by
  have hm : left ∈ _root_.DLDS.Compression.MixedEliminationContraction.outgoing d u := by rw [h]; simp
  simpa [_root_.DLDS.Compression.MixedEliminationContraction.outgoing] using hm


end DLDS.Compression.FirstStep

end
