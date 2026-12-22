import DLDS.Flow.ColouredGraphSize.Counts
import DLDS.Size.Graph.SymbolCount

namespace DLDS.Size.AncestralWords

/-- The letters seen at one offset on records arriving at a vertex.
An exhausted word contributes none. The other endpoint is unrestricted. -/
def slotLetters (g : Graph) (v : Vertex) (i : Nat) : Finset (Option Nat) :=
  ((g.PATHS.filter (fun a => a.END == v)).map (fun a => a.COLOURS[i]?)).toFinset

/-- Number of combinations if the offsets can be chosen independently. -/
def slotProduct (g : Graph) (v : Vertex) : Nat :=
  ∏ i : Fin (GraphSymbolSize.wmax g), (slotLetters g v i.val).card

def endpointSlotBound (g : Graph) : Nat :=
  ((g.PATHS.map Ancestral.END).toFinset).sup (slotProduct g)
end DLDS.Size.AncestralWords
