import DLDS.Compression.Export.CompactPolynomial
import DLDS.Compression.SharingPaths.PolynomialChain
import DLDS.Size.Cost.CombinedRoutesComplete

 

set_option maxHeartbeats 1600000
open DLDS.Flow.Semantic DLDS.Size.SharingPaths
namespace DLDS.Size.PackageBounds
open DLDS.Flow.Compact

theorem compact_paths (k : Nat) : ancestryCount k ≤ _root_.DLDS.Size.SharingChain.sparseAncestryBound k := by
  apply (paths_length k).trans
  rw [DLDS.Compression.Output.package_identity]
  exact combinedRoutes_ancestry_bound k


def bitBound (k : Nat) := 2462193537404*(k+1)^13*(_root_.DLDS.Size.SharingChain.sparseAncestryBound k+1)

theorem compact_bits (k : Nat) : (DLDS.Encoding.encode (package k)).length ≤ bitBound k :=
  (literal_parameter_bound k).trans (Nat.mul_le_mul_left _ (Nat.add_le_add_right (compact_paths k) 1))


end DLDS.Size.PackageBounds
