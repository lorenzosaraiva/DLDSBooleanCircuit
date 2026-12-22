import DLDS.Flow.FactoredCertificate.StoredSize
import DLDS.Encoding.PackageBits

namespace DLDS.Flow.FactoredCertificate
open Routes DLDS.Encoding.BitCost DLDS.Size.CheckerCost

/-- Encode both lists of a block, with a length prefix on each inner and outer list. -/
def blockCodec : Codec Block := mapCodec
  (pair (list (list formula)) (list (list natural)))
  (fun b => (b.dependencies,b.paths)) (fun (ds,ps) => some ⟨ds,ps⟩)
  (by intro b; cases b; rfl)

/-- The stored graph precedes the list of keyed rows and their blocks. -/
def storedCodec : Codec Stored := mapCodec (pair graph (list (pair vertex (list blockCodec))))
  (fun f => (f.graph,f.rows)) (fun (g,rows) => some ⟨g,rows⟩) (by intro f; cases f; rfl)

def encodedLength (f : Stored) : Nat := (storedCodec.encode f).length

abbrev dependencyBits := Cost.list Cost.formula
abbrev wordBits := Cost.list Cost.numeral
def blockBits (b : Block) := Cost.list dependencyBits b.dependencies + Cost.list wordBits b.paths
def keyedRowBits (e : Vertex × Row) := Cost.vertex e.1 + Cost.list blockBits e.2

private theorem block_length (b : Block) : (blockCodec.encode b).length = blockBits b := by
  change (((list (list formula)).encode b.dependencies) ++ ((list (list natural)).encode b.paths)).length = _
  rw [List.length_append]
  exact congrArg₂ Nat.add
    (measured_list _ dependencyBits (measured_list formula Cost.formula formula_length) _)
    (measured_list _ wordBits (measured_list natural Cost.numeral natural_length) _)

private theorem keyed_length (e : Vertex × Row) :
    ((pair vertex (list blockCodec)).encode e).length = keyedRowBits e := by
  simp only [pair,List.length_append,vertex_length,measured_list _ _ block_length,keyedRowBits]

theorem stored_length (f : Stored) :
    encodedLength f = Cost.graph f.graph + Cost.list keyedRowBits f.rows := by
  change (graph.encode f.graph ++ (list (pair vertex (list blockCodec))).encode f.rows).length = _
  rw [List.length_append,graph_length,measured_list _ keyedRowBits keyed_length]

end DLDS.Flow.FactoredCertificate
