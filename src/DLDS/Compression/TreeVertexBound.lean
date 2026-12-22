import DLDS.Compression.ContractionScan.Separation
import DLDS.Compression.ContractionScan.Geometry

namespace DLDS.Compression

theorem compress_vertex_bound_of_tree (t : NaturalDeduction.Tree)
    (separated : Size.GraphSymbolSize.Roles (compress t)) :
    (compress t).NODES.length ≤ (t.height + 1) * Size.LabelContext.formulaCount t := by
  have dims := ContractionScan.output_dimensions t
  exact (compress_vertex_bound t separated).trans
    (Nat.mul_le_mul (Nat.add_le_add_right dims.1 1) dims.2)

end DLDS.Compression
