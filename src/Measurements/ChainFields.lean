import Measurements.Replay
import Measurements.GraphInputs

namespace Measurements.GraphInputs
open Lean DLDS.Flow.ProductionFlow
abbrev State := DLDS.Compression.Fusion.State

def subformulas : Formula → List Formula
  | .atom s => [.atom s]
  | .implication a b => .implication a b :: subformulas a ++ subformulas b

 
def displayed (fs : List Formula) (s : String) : Except String Formula := do
  let [f] := fs.filter (fun f => reprStr f == s) | throw s!"missing or ambiguous formula {s}"
  return f

def vertexByNumber (vs : List Vertex) (i : Nat) : Except String Vertex := do
  let [v] := vs.filter (fun v => v.NUMBER == i) | throw s!"missing or repeated vertex {i}"
  return v

abbrev UseData := Nat × Nat × List String
abbrev SeedData := String × Nat × List Nat

def parseUse (vs : List Vertex) (fs : List Formula) (x : UseData) : Except String (Use Vertex) := do
  return ⟨← vertexByNumber vs x.1,x.2.1,← x.2.2.mapM (displayed fs)⟩

def parseSeed (vs : List Vertex) (x : SeedData) : Except String (Seed Vertex) := do
  match x.1 with
  | "plain" => return .plain
  | "addressed" => return .addressed (← vertexByNumber vs x.2.1) x.2.2
  | _ => throw "unknown seed"

def parseProduction (vs : List Vertex) (fs : List Formula) (j : Json) : Except String (Rule Vertex) := do
  if let .ok (seeds : List SeedData) := j.getObjValAs? _ "hyp" then return .hyp (← seeds.mapM (parseSeed vs))
  if let .ok (a,u,seeds) := j.getObjValAs? (String × UseData × List SeedData) "intro" then
    return .intro (← displayed fs a) (← parseUse vs fs u) (← seeds.mapM (parseSeed vs))
  let (u,v,seeds) ← j.getObjValAs? (UseData × UseData × List SeedData) "elim"
  return .elim (← parseUse vs fs u) (← parseUse vs fs v) (← seeds.mapM (parseSeed vs))

/-- Read graph and table from saved fields, verifying all four fields by reserialization. -/
def readChainFields (t : Tree) (j : Json) : Except String State := do
  let input := (DLDS.Compression.initial t).graph
  let fs := ((input.NODES.map Vertex.FORMULA).flatMap subformulas).eraseDups
  let nodes ← j.getObjValAs? (List (Nat × Nat × String × Bool × Bool × List Nat)) "nodes"
  let vs ← nodes.mapM fun (i,l,f,h,c,history) => do
    let original ← vertexByNumber input.NODES i
    unless reprStr original.FORMULA == f do throw s!"formula mismatch at {i}"
    return Vertex.node i l original.FORMULA h c history
  let edges ← j.getObjValAs? (List (Nat × Nat × Nat × List String)) "edges"
  let es ← edges.mapM fun (a,b,c,l) => do
    return Deduction.edge (← vertexByNumber vs a) (← vertexByNumber vs b) c (← l.mapM (displayed fs))
  let paths ← j.getObjValAs? (List (Nat × Nat × List Nat)) "paths"
  let ps ← paths.mapM fun (a,b,word) => do
    return Ancestral.path (← vertexByNumber vs a) (← vertexByNumber vs b) word
  let entries ← j.getObjValAs? (List (Nat × Json)) "table"
  let tb ← entries.mapM fun (i,p) => do return (← vertexByNumber vs i, ← parseProduction vs fs p)
  let s : State := ⟨.dlds vs es ps,tb⟩
  for (key,value) in Measurements.snapshotFields s do
    unless value == (← j.getObjVal? key) do throw s!"changed snapshot field {key}"
  return s

/-- When a short snapshot has ambiguous printed formulas, validate its saved merge trace and all final fields. -/
def chainState (t : Tree) (j : Json) : IO State := do
  match readChainFields t j with
  | .ok state => return state
  | .error message =>
    unless t.nodeCount ≤ 40 do throw (IO.userError message)
    let events ← IO.ofExcept (j.getObjValAs? (List (String × Nat × Nat × String)) "events")
    let mut state := DLDS.Compression.initial t
    for (phase,left,right,label) in events do
      let some (u,v) := Measurements.matchPair state.graph left right | throw (IO.userError "missing recorded pair")
      let some action := DLDS.Compression.Ancestry.AncestrySchedule.action (← Measurements.phaseOf phase) state u v
        | throw (IO.userError "missing recorded action")
      unless action.name == Measurements.eventName label do throw (IO.userError "recorded action differs")
      state := action.next
    let exported := DLDS.Compression.Output.exportState state
    for (field,value) in Measurements.snapshotFields exported do
      unless value == (← IO.ofExcept (j.getObjVal? field)) do throw (IO.userError s!"replay differs at {field}")
    return exported

end Measurements.GraphInputs
