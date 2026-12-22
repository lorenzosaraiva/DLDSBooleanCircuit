import DLDS.NonHamiltonicity.PositionalProof.MissingClosure
import DLDS.NonHamiltonicity.GraphProof.PathChecked

namespace DLDS.Instances.FiveVertices
open DLDS.NonHamiltonicity DLDS.NonHamiltonicity.HamiltonianContext.Positional

def edgeAndThreeIsolates : SourceGraphData := ⟨5,[1,2,3,4,5],[(1,2)],true⟩
def pathAndTwoIsolates : SourceGraphData := ⟨5,[1,2,3,4,5],[(1,2),(2,3)],true⟩
def matchingAndIsolate : SourceGraphData := ⟨5,[1,2,3,4,5],[(1,2),(3,4)],true⟩

def inputs : List (String × SourceGraphData) := [
  ("E5", GraphProof.EmptyGraph.source 5), ("K2+3K1", edgeAndThreeIsolates),
  ("P3+2K1", pathAndTwoIsolates), ("2K2+K1", matchingAndIsolate), ("P5", GraphProof.PathGraph.source 5)]
end DLDS.Instances.FiveVertices
