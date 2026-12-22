import DLDS.Compression.SharingChain.OutputAccounting
import DLDS.Size.Graph.TreeParameterBound

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Size.GraphSymbolSize DLDS.Size.CrossCertificate
namespace DLDS.Size.SharingChain

def sizeFromAncestry (k A : Nat) : Nat :=
  _root_.DLDS.Flow.Compact.nodeBudget k + (_root_.DLDS.Flow.Compact.nodeBudget k)^2 * (4*k+5) + A*(3*k+3)

theorem graph_size_of_ancestry (k A : Nat)
    (paths : (DLDS.Compression.Output.execute k).state.graph.PATHS.length ≤ A) :
    _root_.DLDS.Size.graphSize (DLDS.Compression.Output.execute k).state.graph ≤ sizeFromAncestry k A := by
  have pars := DLDS.Compression.parameters_of_shapeKeys _ _ (DLDS.Flow.Size.execute_shapeKeys k)
  have ini := DLDS.Compression.initial_parameters (DLDS.Size.SharingFamily.tree k)
  have vocab := (pars.2.trans ini.2).trans (input_vocabulary k)
  have words := (output_word_height k).trans ((pars.1.trans ini.1).trans (input_height k))
  have nodes := DLDS.Flow.Size.hc_nodes_polynomial k
  have edges := DLDS.Flow.Size.hc_edges_polynomial k
  have labels : max 1 (m (DLDS.Compression.Output.execute k).state.graph) ≤ 4*k+2 :=
    max_le (by omega) vocab
  apply (deductionSize_bound_total _).trans
  dsimp only [sizeFromAncestry,_root_.DLDS.Flow.Compact.nodeBudget]
  calc
    _ ≤ ((3*k+2)*(4*k+2)) + ((3*k+2)*(4*k+2))^2*(3+(4*k+2)) +
        A*(2+(3*k+1)) := Nat.add_le_add
      (Nat.add_le_add nodes (Nat.mul_le_mul edges (Nat.add_le_add_left labels 3)))
      (Nat.mul_le_mul paths (Nat.add_le_add_left words 2))
    _ = _ := by ring

theorem graph_size_of_sparse (k : Nat)
    (sparse : SparseWords (DLDS.Compression.Output.execute k).state.graph) :
    _root_.DLDS.Size.graphSize (DLDS.Compression.Output.execute k).state.graph ≤ sizeFromAncestry k (sparseAncestryBound k) :=
  graph_size_of_ancestry k _ (ancestry_of_sparse k sparse)


end DLDS.Size.SharingChain
