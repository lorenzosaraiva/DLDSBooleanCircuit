import DLDS.Compression.CompactForm.Geometry
import DLDS.Compression.RuleCatalogue.Rules
import Measurements.Objects

 

namespace Measurements.RegisteredInputs.TwoChains
open DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
inductive Side where | A | B
def Y (i : Nat) : Formula := .atom s!"Y{i}"
def X (i : Nat) : Formula := .atom s!"X{i}"
def P (i : Nat) : Formula := .atom s!"P{i}"
def Q (i : Nat) : Formula := .atom s!"Q{i}"
def Z : Formula := .atom "Z"
def p : Side → Nat → Formula | .A => P | .B => Q
def x (s : Side) (i : Nat) : DLDS.NaturalDeduction.Tree :=
  .elim (p s i) (X i) (.hyp (p s i >> X i)) (.hyp (p s i))
def chain (s : Side) : Nat → DLDS.NaturalDeduction.Tree
  | 0 => .hyp (Y 0)
  | i+1 => .elim (X (i+1)) (Y (i+1))
      (.elim (Y i) (X (i+1) >> Y (i+1))
        (.hyp (Y i >> (X (i+1) >> Y (i+1)))) (chain s i))
      (x s (i+1))
def body (m : Nat) : DLDS.NaturalDeduction.Tree := .elim (Y m) Z
  (.elim (Y m) (Y m >> Z) (.hyp (Y m >> (Y m >> Z))) (chain .A m))
  (.elim (Y m) (Y m) (.hyp (Y m >> Y m)) (chain .B m))
def cross (m : Nat) : DLDS.NaturalDeduction.Tree := closeDependencies (body m)
end Measurements.RegisteredInputs.TwoChains

namespace Measurements.RegisteredInputs
open DLDS.Compression DLDS.Compression.RuleCatalogue

def downTag : Rule → Option MdeTranscription.Rule
  | .contextCommonHypothesisHypothesis => some .edgeHypotheses
  | .contextDistinctHypothesisHypothesis => some .vertexHypotheses
  | .contextCommonExtendedHypothesis => some .edgeExtendedHypothesis
  | .contextDistinctExtendedHypothesis => some .vertexExtendedHypothesis
  | _ => none

def ofEvent? (name : String) : Option Rule :=
  Rule.all.find? fun r => match downTag r with
    | some tag => name == reprStr tag ++ "+retained-addresses"
    | none => name == r.name ++ "+ancestry-paths" || name == r.name ++ "+empty-label+ancestry-paths"

end Measurements.RegisteredInputs

namespace Measurements
open Lean DLDS.Compression DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Compression.RuleCatalogue
open DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

def readJson (p : System.FilePath) : IO Json := do
  IO.ofExcept (Json.parse (← IO.FS.readFile p))

def readPlainFormula : Nat → Json → Except String Formula
  | 0, _ => throw "formula depth"
  | n+1, j => do
    if (← j.getObjValAs? String "kind") == "atom" then return .atom (← j.getObjValAs? String "symbol")
    return .implication (← readPlainFormula n (← j.getObjVal? "antecedent")) (← readPlainFormula n (← j.getObjVal? "consequent"))

def plainTree (j : Json) : Except String DLDS.NaturalDeduction.Tree := do
  let nodes ← (← j.getArr?).toList.mapM fun row => do
    return (⟨← row.getObjValAs? Nat "id", ← readPlainFormula 2048 (← row.getObjVal? "formula"),
      ← row.getObjValAs? (List Nat) "premises"⟩ : PlainNode)
  return closeDependencies (← importPlainTree nodes).body

def savedTree (data : System.FilePath) (key kind name : String) : IO DLDS.NaturalDeduction.Tree := do
  if kind == "five" then return ← IO.ofExcept (plainTree (← readJson (data / "trees" / (key ++ ".json"))))
  let some (_,d,t) := RegisteredInputs.registered.find? (fun a => a.1 == name) | throw (IO.userError name)
  match kind with
  | "registered" => return t
  | "covering" => return RegisteredInputs.witnessTree .covering d
  | "positional" => return RegisteredInputs.witnessTree .positional d
  | _ => throw (IO.userError kind)

def matchPair (d : Graph) (i j : Nat) : Option (Vertex × Vertex) := do
  return (← d.NODES.find? (fun v => v.NUMBER == i), ← d.NODES.find? (fun v => v.NUMBER == j))

def eventName (s : String) : String :=
  if s.startsWith "MdeTranscription.Rule." then "DLDS.Compression." ++ s else s

def phaseOf (s : String) : IO Phase :=
  if s == "mue" || s.endsWith ".mue" then pure .mue else
  if s == "mde" || s.endsWith ".mde" then pure .mde else throw (IO.userError s)

def ruleGroup (r : Rule) : String :=
  if r == .contextCommonExtendedHypothesis || r == .contextDistinctExtendedHypothesis then "II hypotheses" else
  match r.shape.stage with
  | .fresh => "0"
  | .extended => "I"
  | .context => "II"
  | .extendedContext => "III"

namespace CensusShapes
open DLDS.Compression.Fusion DLDS.Compression.SharingFamily
def roles (s : State) (v : Vertex) : List String :=
  (s.productionList.filterMap fun (x,r) => if x != v then none else
    some (match r with | .hyp _ => "H" | .intro .. => "I" | .elim .. => "E")).eraseDups

def geometry (d : Graph) (u v : Vertex) : String :=
  let left := ((_root_.DLDS.Compression.MixedEliminationContraction.outgoing d u).map Deduction.END).eraseDups
  let right := ((_root_.DLDS.Compression.MixedEliminationContraction.outgoing d v).map Deduction.END).eraseDups
  if left.isEmpty || right.isEmpty then "no consumer"
  else if left.length == 1 && right == left then "one common consumer"
  else if left.all (fun x => !right.contains x) then "distinct"
  else if left.all right.contains && right.all left.contains then "multiple common consumers"
  else "partial overlap"

def centreKinds (s : State) (v : Vertex) : List Contraction.Kind :=
  if v.COLLAPSED then [.extended] else
    (roles s v).filterMap fun a => match a with
      | "H" => some .hypothesis | "I" => some .introduction | "E" => some .elimination | _ => none

def shapeKeys (s : State) (u v : Vertex) : List Shape := Id.run do
  let some relation := (match geometry s.graph u v with
    | "one common consumer" => some Consumer.common | "distinct" => some Consumer.distinct | _ => none) | return []
  let hasArrows := !(_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph u ++ _root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph v).isEmpty
  let stage : Stage := if u.COLLAPSED then (if hasArrows then .extendedContext else .extended)
    else if hasArrows then .context else .fresh
  let stages := if u.COLLAPSED && hasArrows && pureHyp s.graph u && pureHyp s.graph v then [Stage.context,stage] else [stage]
  return stages.flatMap fun phase => (centreKinds s u).flatMap fun l => (centreKinds s v).map fun r => ⟨phase,relation,l,r⟩

def catalogueShape? (s : State) (u v : Vertex) : Option Rule := Id.run do
  let keys := shapeKeys s u v
  let shapes := Rule.all.filter (fun r => keys.contains r.shape)
  return (shapes.find? (fun r => r == .contextCommonExtendedHypothesis || r == .contextDistinctExtendedHypothesis)).orElse fun _ => shapes.head?

end CensusShapes

def extensionNames (data : System.FilePath) : IO (List (String × String)) := do
  let lines ← IO.FS.lines (data / "extension-names.tsv")
  lines.toList.tail!.mapM fun row => do
    let [action,name] := row.splitOn "\t" | throw (IO.userError "invalid extension name row")
    return (action,name)

abbrev Descriptor := String × String × String
abbrev Merge := String × String × Nat × Nat

def replay (data : System.FilePath) (annotations : List (String × String)) (d : Descriptor) :
    IO (List String) := do
  let (key,kind,name) := d
  let t ← savedTree data key kind name
  let doc ← readJson (data / "states" / (key ++ ".events.json"))
  let events ← IO.ofExcept (doc.getObjValAs? (List Merge) "merges")
  let mut state := DLDS.Compression.initial t
  let mut labels := []
  for ((ph,label,i,j),idx) in events.zipIdx do
    let some (u,v) := matchPair state.graph i j | throw (IO.userError s!"{key}/{idx}: missing vertex")
    let phase ← phaseOf ph
    let next ← if label == "separate-use" then IO.ofExcept (DistinctUses.plan state u v) else do
      let some a := EmptyRoute.action phase state u v | throw (IO.userError s!"{key}/{idx}: no action")
      unless a.name == eventName label do throw (IO.userError s!"{key}/{idx}: {a.name} versus {label}")
      pure a.next
    let shape ← if label == "separate-use" then pure label else match RegisteredInputs.ofEvent? (eventName label) with
      | some r => pure r.name
      | none => do
        if let some recorded := annotations.lookup s!"{key}:{idx+1}" then
          let shapes := CensusShapes.shapeKeys state u v
          unless Rule.all.any (fun r => r.name == recorded && shapes.contains r.shape) do
            throw (IO.userError s!"unexpected shape at {key}/{idx+1}")
          pure recorded
        else
          match CensusShapes.catalogueShape? state u v with
          | some r => pure r.name
          | none => IO.ofExcept ((annotations.lookup label).elim (.error label) Except.ok)
    labels := shape :: labels
    state := next
  let p ← loadBits (data / "states" / (key ++ ".bits"))
  let g := DLDS.Flow.Compact.graphOf state.graph
  unless g == p.graph && DLDS.Flow.productions g == p.productionList do throw (IO.userError s!"{key}: final state differs")
  unless p.graph == DLDS.Compression.compressCompact t do throw (IO.userError s!"{key}: compressed graph differs")
  return labels

def census (data : System.FilePath) : IO Unit := do
  let files := (← (data / "states").readDir).toList.map (·.fileName)
  let keys := ((files.filter (·.endsWith ".events.json")).map (fun f => (f.dropEnd ".events.json".length).toString)).mergeSort
  let states := ((files.filter (·.endsWith ".bits")).map (fun f => (f.dropEnd ".bits".length).toString)).mergeSort
  unless keys == states do throw (IO.userError "state and event archives have different keys")
  let runs ← keys.mapM fun key => do
    let [kind, stem] := key.splitOn "-" | throw (IO.userError key)
    if kind == "five" then return (key,kind,stem)
    let some (_,_,name) := instanceKeys.find? (fun r => r.2.1 == stem) | throw (IO.userError key)
    return (key,kind,name)
  let rows ← extensionNames data
  let mut labels := []
  for descriptor in runs do
    let seen ← replay data rows descriptor
    labels := seen ++ labels
  let frequencies := Rule.all.map fun r => (r,labels.count r.name)
  let groups := ["0","I","II","II hypotheses","III"]
  emit "rules" "merges" (groups.map fun g =>
    (g,((frequencies.filter (fun r => ruleGroup r.1 == g)).map Prod.snd).sum))
  emit "rules" "merges" [("catalogue",(frequencies.map Prod.snd).sum),("shared_edge",labels.count "shared_edge"),
    ("shared_consumer",labels.count "shared_consumer"),("total",labels.length),
    ("names_observed",(frequencies.filter (fun x => x.2 > 0)).length),("names_total",Rule.all.length),
    ("most_frequent",(frequencies.map Prod.snd).foldl max 0)]
  emit "rules" "names" (groups.map fun g => (g,(Rule.all.filter fun r => ruleGroup r == g).length))

def vertexData (v : Vertex) : Json :=
  toJson (v.NUMBER,v.LEVEL,reprStr v.FORMULA,v.HYPOTHESIS,v.COLLAPSED,v.PAST)
def useData (u : DLDS.Flow.ProductionFlow.Use Vertex) : Json :=
  toJson (u.port.NUMBER,u.colour,u.label.map reprStr)
def seedData : DLDS.Flow.ProductionFlow.Seed Vertex → Json
  | .plain => toJson ("plain",0,([] : List Nat))
  | .addressed v w => toJson ("addressed",v.NUMBER,w)
def productionData : DLDS.Flow.ProductionFlow.Rule Vertex → Json
  | .hyp ss => Json.mkObj [("hyp",toJson (ss.map seedData))]
  | .intro a u ss => Json.mkObj [("intro",toJson (reprStr a,useData u,ss.map seedData))]
  | .elim u v ss => Json.mkObj [("elim",toJson (useData u,useData v,ss.map seedData))]
def snapshotFields (s : State) : List (String × Json) :=
  [
    ("nodes",toJson (s.graph.NODES.map vertexData)),
    ("edges",toJson (s.graph.EDGES.map fun e =>
      (e.START.NUMBER,e.END.NUMBER,e.COLOUR,e.DEPENDENCY.map reprStr))),
    ("paths",toJson (s.graph.PATHS.map fun a => (a.START.NUMBER,a.END.NUMBER,a.COLOURS))),
    ("table",toJson (s.productionList.map fun (v,p) => (v.NUMBER,productionData p)))]

def twoChains (data : System.FilePath) : IO Unit := do
  let doc ← readJson (data / "two-chains.json")
  let rows ← IO.ofExcept doc.getArr?
  for row in rows do
    let k ← IO.ofExcept (row.getObjValAs? Nat "m")
    if k == 0 then continue
    let t := RegisteredInputs.TwoChains.cross k
    let mut state := DLDS.Compression.initial t
    let events ← IO.ofExcept (row.getObjValAs? (List (String × Nat × Nat × String)) "events")
    for (ph,i,j,label) in events do
      let some (u,v) := matchPair state.graph i j | throw (IO.userError s!"two chains {k}: missing vertex")
      let some a := Ancestry.AncestrySchedule.action (← phaseOf ph) state u v
        | throw (IO.userError s!"two chains {k}: missing action")
      unless a.name == eventName label do throw (IO.userError s!"two chains {k}: {a.name} versus {label}")
      state := a.next
    let exported := DLDS.Compression.Output.exportState state
    for (field, value) in snapshotFields exported do
      unless value == (← IO.ofExcept (row.getObjVal? field)) do
        throw (IO.userError s!"two chains {k}: saved {field} differs after replay")
    let full := DLDS.Compression.Output.packageOf exported
    let filtered := DLDS.Size.Witness.package t state
    emit "two_chains" (toString k) [("nodes",t.nodeCount),("full_routes",DLDS.Size.routeCount full.certificate),
      ("full_longest",longestRow full.certificate),("filtered_routes",DLDS.Size.routeCount filtered.certificate),
      ("filtered_longest",longestRow filtered.certificate)]


end Measurements
