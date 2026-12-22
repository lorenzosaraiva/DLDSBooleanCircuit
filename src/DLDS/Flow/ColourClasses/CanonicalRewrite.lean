import DLDS.Compression.Ancestry.Transport
import DLDS.Compression.Rules.Fusion

 

open DLDS.Flow.Semantic DLDS.Compression.Fusion DLDS.Flow.ProductionFlow
namespace DLDS.Size.ColourClasses

def key (e : Deduction) : Vertex × List Formula := (e.END,e.DEPENDENCY)

def classColours (d : Graph) (source : Vertex) (target : Vertex × List Formula) : List Nat :=
  (d.EDGES.filter fun e => e.START == source && key e == target).map Deduction.COLOUR

def representative (d : Graph) (source : Vertex) (target : Vertex × List Formula) : Nat :=
  (classColours d source target).min?.getD 0

def rewriteEdge (d : Graph) (e : Deduction) : Deduction :=
  edge e.START e.END (representative d e.START (key e)) e.DEPENDENCY

/-- Replaces the colours of equivalent outgoing uses by their representatives, transports the ancestral words and removes duplicate records. -/
def _root_.DLDS.Size.rewriteColours (d : Graph) : Graph :=
  dlds d.NODES (d.EDGES.map (rewriteEdge d)).eraseDups
    (d.PATHS.flatMap (DLDS.Compression.Ancestry.carry d (rewriteEdge d) id)).eraseDups


def outgoingClasses (d : Graph) (source : Vertex) : Finset (Vertex × List Formula) :=
  ((d.EDGES.filter fun e => e.START == source).map key).toFinset

end DLDS.Size.ColourClasses
