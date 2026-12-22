import Measurements.Replay

 

namespace Measurements.CensusShapes
open Lean DLDS.Compression DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.RuleCatalogue
def schema (annotations : List (String × String)) (s : State) (u v : Vertex) (label : String) : String := Id.run do
  if let some r := RegisteredInputs.ofEvent? label then return r.name
  if label=="separate-use" then return label
  let plan := (Contraction.plan s.graph u v).toOption.orElse fun _ => (EmptyRoute.plan s.graph u v).toOption
  let tag := (MixedEliminationContraction.applyPair s.graph u v).map Prod.fst
  if let some r := Rule.all.find? (fun r => match RegisteredInputs.downTag r with
      | some t => tag==some t | none => plan.any (fun p => p.ruleName==r.name)) then return r.name
  if let some r := catalogueShape? s u v then return r.name
  return (annotations.lookup label).getD label

/-- Replay only the saved successful contractions; retain the ordered category of every event. -/
def replay (t : DLDS.NaturalDeduction.Tree) (file : System.FilePath) : IO Unit := do
  let annotations ← extensionNames "inputs"
  let j ← readJson file
  let rows ← IO.ofExcept (j.getObjVal? "events" >>= Json.getArr?)
  let mut s := initial t
  let mut classes := #[]
  for row in rows do
    let (p,i,k,label) ← IO.ofExcept (fromJson? (α := String × Nat × Nat × String) row)
    let ph ← phaseOf p
    let some (u,v) := matchPair s.graph i k | throw (IO.userError "missing replay vertex")
    classes := classes.push (schema annotations s u v label)
    if label=="separate-use" then s ← IO.ofExcept (DistinctUses.plan s u v)
    else
      let some a := EmptyRoute.action ph s u v | throw (IO.userError "missing ordinary action")
      unless a.name==label do throw (IO.userError s!"logged action {label} differs from {a.name}")
      s := a.next
  unless s.graph.NODES.length == (← IO.ofExcept (j.getObjValAs? Nat "vertices")) &&
      s.graph.EDGES.length == (← IO.ofExcept (j.getObjValAs? Nat "edges")) do
    throw (IO.userError "final graph dimensions differ")
  if let some storedFile := (j.getObjValAs? String "storedState").toOption then
    let stored ← loadBits storedFile
    let g := DLDS.Flow.Compact.graphOf s.graph
    unless g == stored.graph && DLDS.Flow.productions g == stored.productionList do
      throw (IO.userError "final graph or table differs from stored control")
  IO.println (toJson classes).compress
end Measurements.CensusShapes
