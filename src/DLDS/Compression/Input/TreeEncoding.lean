import DLDS.Flow.Grid.NaturalDeduction.GridSoundness

 

open DLDS.Flow.Semantic
open DLDS.Flow.GridCertificateSoundness


namespace DLDS.Compression.HorizontalCompressionInput


def RootAt (d : Graph) (root : Vertex) : Prop :=
  root ∈ d.NODES ∧ Graph.neighborhood.outgoing root d = []

def UniqueRootAt (d : Graph) (root : Vertex) : Prop :=
  RootAt d root ∧
    ∀ candidate ∈ d.NODES,
      Graph.neighborhood.outgoing candidate d = [] → candidate = root



structure EncodedNDSubtree where
  root : Vertex
  nodes : List Vertex
  edges : List Deduction
  next : Nat

/-- Encodes the tree recursively at the supplied starting number and level, assembling the vertices and deductions for its inference nodes. -/
def encodeNDTreeAt : DLDS.NaturalDeduction.Tree → Nat → Nat → EncodedNDSubtree
  | .hyp formula, level, next =>
      let root := node next level formula true false []
      { root, nodes := [root], edges := [], next := next + 1 }
  | .intro alpha beta premise, level, next =>
      let root := node next level (alpha >> beta) false false []
      let encodedPremise := encodeNDTreeAt premise (level + 1) (next + 1)
      { root
        nodes := root :: encodedPremise.nodes
        edges := edge encodedPremise.root root 0
          (_root_.DLDS.Flow.normalizeDep premise.dependencies) :: encodedPremise.edges
        next := encodedPremise.next }
  | .elim _ beta major minor, level, next =>
      let root := node next level beta false false []
      let encodedMajor := encodeNDTreeAt major (level + 1) (next + 1)
      let encodedMinor := encodeNDTreeAt minor (level + 1) encodedMajor.next
      { root
        nodes := root :: (encodedMajor.nodes ++ encodedMinor.nodes)
        edges :=
          edge encodedMajor.root root 0 (_root_.DLDS.Flow.normalizeDep major.dependencies) ::
          edge encodedMinor.root root 0 (_root_.DLDS.Flow.normalizeDep minor.dependencies) ::
          (encodedMajor.edges ++ encodedMinor.edges)
        next := encodedMinor.next }

def ndTreeToGraph (tree : DLDS.NaturalDeduction.Tree) : Graph :=
  let encoded := encodeNDTreeAt tree 0 1
  dlds encoded.nodes encoded.edges []

@[simp] theorem ndTreeToGraph_paths (tree : DLDS.NaturalDeduction.Tree) :
    (ndTreeToGraph tree).PATHS = [] := by
  rfl






end DLDS.Compression.HorizontalCompressionInput

 

open DLDS.Flow.Semantic
namespace DLDS.Size.AuthorizedLabelMultiplicity


open DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput


def NonemptyInputLabels (t : DLDS.NaturalDeduction.Tree) : Prop := ∀ e ∈ (ndTreeToGraph t).EDGES, e.DEPENDENCY ≠ []


end DLDS.Size.AuthorizedLabelMultiplicity
