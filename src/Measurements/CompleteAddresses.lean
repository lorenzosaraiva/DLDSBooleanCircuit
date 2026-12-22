import Measurements.ProofInputs

 

namespace Measurements.CompleteAddresses
open DLDS.Compression.HorizontalCompressionInput DLDS.Flow

/-- A class key for an occurrence in the original numbered proof. -/
abbrev Partition := Vertex → Nat

def statePartition (g : Graph) (v : Vertex) : Nat := (AuthorizedZone.locate g v).NUMBER

def fullPartition (g : Graph) (v : Vertex) : Nat :=
  ((g.NODES.find? fun x => x.LEVEL==v.LEVEL && x.FORMULA==v.FORMULA).getD v).NUMBER

private def walk (steps : Std.HashMap Nat (Nat × Deduction)) : Nat → Nat → List Deduction
  | 0, _ => []
  | fuel+1, n => match steps[n]? with
    | none => []
    | some (next,e) => e :: walk steps fuel next

/-- Number classes by their first input occurrence. Label each use by the original edge context. -/
def build (source : Graph) (partition : Partition) : Graph := Id.run do
  let numbered := source.NODES.map fun x => (x,partition x)
  let keys := (numbered.map Prod.snd).eraseDups
  let classes := keys.filterMap fun k => do
    let members := (numbered.filter fun p => p.2==k).map Prod.fst
    let v :: rest := members | none
    let rep := node v.NUMBER v.LEVEL v.FORMULA (members.any Vertex.HYPOTHESIS)
      (!rest.isEmpty) (rest.map Vertex.NUMBER)
    return (k,rep)
  let byClass := Std.HashMap.ofList classes
  let byNumber := Std.HashMap.ofList (numbered.map fun (v,k) => (v.NUMBER,byClass[k]?.getD v))
  let rep (v : Vertex) := byNumber[v.NUMBER]?.getD v
  let mapped := source.EDGES.map fun e => edge (rep e.START) (rep e.END) 0 e.DEPENDENCY
  let uses := mapped.eraseDups
  let vertices := classes.map Prod.snd
  let palette := vertices.flatMap fun v =>
    let outgoing := uses.filter (fun e => e.START==v)
    outgoing.zipIdx.map fun (e,i) => (e,if outgoing.length==1 then 0 else i+1)
  let recolour (e : Deduction) := edge e.START e.END ((palette.lookup e).getD 0) e.DEPENDENCY
  let coloured := uses.map recolour
  let steps := Std.HashMap.ofList ((source.EDGES.zip mapped).map fun (e,q) =>
    (e.START.NUMBER,e.END.NUMBER,recolour q))
  let paths := (source.NODES.filter Vertex.HYPOTHESIS).filterMap fun h => do
    let trail := ((walk steps (h.LEVEL+1) h.NUMBER).reverse.dropWhile (fun e => e.COLOUR==0))
    let last :: _ := trail | none
    return Ancestral.path last.END (rep h) ((trail.map Deduction.COLOUR).reverse)
  return dlds vertices coloured paths.eraseDups


end Measurements.CompleteAddresses
