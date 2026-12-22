import DLDS.Compression.SharingChain.FiniteCatalogue
import DLDS.Compression.SharingPaths.CompletedColours

 

open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Size.CrossCertificate
namespace DLDS.Size.SharingPaths


def sizePolynomial (k : Nat) : Nat :=
  _root_.DLDS.Flow.Compact.nodeBudget k+(_root_.DLDS.Flow.Compact.nodeBudget k)^2*(4*k+5)+_root_.DLDS.Size.SharingChain.sparseAncestryBound k*(3*k+3)


theorem combinedRoutes_ancestry_bound (k : Nat) :
    (DLDS.Compression.Output.execute k).state.graph.PATHS.length≤_root_.DLDS.Size.SharingChain.sparseAncestryBound k :=
  DLDS.Size.SharingChain.ancestry_of_sparse k (_root_.DLDS.Size.SharingFamily.completed_sparse_words k)

theorem combinedRoutes_graph_size_bound (k : Nat) :
    _root_.DLDS.Size.graphSize (DLDS.Compression.Output.execute k).state.graph≤sizePolynomial k :=
  DLDS.Size.SharingChain.graph_size_of_sparse k (_root_.DLDS.Size.SharingFamily.completed_sparse_words k)


end DLDS.Size.SharingPaths
