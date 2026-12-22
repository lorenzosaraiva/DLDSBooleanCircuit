import DLDS.Graph.DeductionGraph


namespace DLDS.Compression.LeafAncestry


/-- The vertices reached by paths starting at `start` that spell the entire `word`.

The empty word reaches the starting vertex. For each successive colour,
only outgoing edges with that colour contribute an endpoint. Duplicate
vertices are removed after each letter, so paths that have converged
contribute a single entry to the next frontier. -/
def wordEnds (graph : Graph) (start : Vertex) (word : List Nat) : List Vertex :=
  word.foldl (fun vertices colour =>
    ((vertices.flatMap fun vertex =>
      (Graph.neighborhood.outgoing vertex graph).filterMap fun edge =>
        if edge.COLOUR == colour then
          some edge.END
        else
          none)).eraseDups)
    [start]


end DLDS.Compression.LeafAncestry
