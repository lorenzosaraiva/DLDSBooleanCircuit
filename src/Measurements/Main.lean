import Measurements.CompactForm
import Measurements.FactoredRows
import Measurements.AddressObservations
import Measurements.OracleLayers
import Measurements.ProofInputs
import DLDS.Instances.FiveVertices.Inputs
import DLDS.Search.Circuit.CombinedPrograms.EmissionCounts

open Lean DLDS DLDS.Compression DLDS.Flow
open Measurements

private def tableTree (series key : String) : IO NaturalDeduction.Tree := do
  if series == "five" then
    let some s := Instances.FiveVertices.inputs.lookup key | throw (IO.userError key)
    let some t := NonHamiltonicity.generate? (RegisteredInputs.edgeB s) s.n |
      throw (IO.userError "input has no generated proof")
    return t
  return ← ProofInputs.loadTree "inputs" series key

def main (args : List String) : IO Unit := do
  let [mode,series,key] := args | throw (IO.userError "expected mode, series and key")
  if mode == "hamiltonian" then
    let graphs ← readJson "inputs/hamiltonian-graphs.json"
    let record ← IO.ofExcept (graphs.getObjVal? key)
    let vs ← IO.ofExcept (record.getObjValAs? (List Nat) "vertices")
    let es ← IO.ofExcept (record.getObjValAs? (List (Nat × Nat)) "edges")
    let graph : NonHamiltonicity.HamiltonianContext.Positional.SourceGraphData := ⟨vs.length,vs,es,true⟩
    IO.println (toJson (NonHamiltonicity.generate? (RegisteredInputs.edgeB graph) graph.n).isNone).compress
    return
  if mode == "catalogue" then
    IO.println (toJson (RuleCatalogue.Rule.all.map fun r => (r.name, ruleGroup r))).compress
    return
  if mode == "grid" then
    let a := Formula.atom "A"
    let goal := Formula.implication a a
    let fs := [a,goal]
    let width := ProofSearch.GridSearch.binaryWidth fs.length 1 2
    let marked := (List.range (2^width)).countP fun n =>
      ProofSearch.GridSearch.prefixMarkedB fs goal 1 2 (ProofSearch.GridSearch.binaryDecode (fun i => n.testBit i.val))
    let program := ProofSearch.GridSearch.binaryPrefixProgram fs goal 1 2
    IO.println (Json.mkObj [("bits",toJson width),("values",toJson (2^width)),("marked",toJson marked),
      ("gates",toJson program.oracle.length),("wires",toJson program.wires)]).compress
    return
  if mode == "compact" then return ← CompactForm.observe "inputs" series key
  if mode == "factored" then
    return ← FactoredRows.run [series,key]
  if mode == "addresses" && series == "enum" then
    let trees ← GraphCompression.smallSource "inputs/trees/terms" (← IO.ofExcept (key.toNat?.elim (.error key) Except.ok))
    let passed := trees.countP fun t =>
      let g := (initial t).graph
      t.wellFormedB && t.dependencies.isEmpty && validB (CompleteAddresses.build g (CompleteAddresses.fullPartition g))
    IO.println (Json.mkObj [("total",toJson trees.length),("passed",toJson passed)]).compress
    return
  let t ← tableTree series key
  if mode == "schemas" then
    let some file ← IO.getEnv "DLDS_CENSUS_INPUT" | throw (IO.userError "missing event list")
    return ← CensusShapes.replay t file
  if mode == "oracle" then
    let p ← if series == "five" then
        pure (Compression.Output.packageOf (Compression.ContractionScan.runTree t).state)
      else
        loadBits (System.FilePath.mk "inputs/states" / (key ++ ".bits"))
    let q := compact p
    let l := layout q
    let gates := Flow.Circuit.programWeight Search.Circuit.Shared.InstructionWeight.gates l q.graph q.productionList
    let steps := Flow.Circuit.programWeight Search.Circuit.Shared.InstructionWeight.steps l q.graph q.productionList
    IO.println (Json.mkObj [("positions",toJson (Positions.positions q.graph).length),
        ("gates",toJson (2*gates+1)),("wires",toJson (l.inputs+steps+1))]).compress
    return
  if mode == "addresses" then
    let g := (initial t).graph
    let h := CompleteAddresses.build g (CompleteAddresses.fullPartition g)
    IO.println (AddressObservations.metrics h).compress
    return
  let g := compress t
  if mode == "words" then
    IO.println (toJson (FactoredRows.maximumWords g)).compress
    return
  if mode == "pairs" then
    IO.println (toJson (Adaptive.pairs g.NODES).isEmpty).compress
    return
  if mode == "registered" then
    let some (_,d,_) := RegisteredInputs.registered.find? (fun item => key == "registered-" ++
      ((instanceKeys.find? (fun k => k.2.2 == item.1)).map (·.2.1)).getD "") | throw (IO.userError key)
    let rewritten := Size.rewriteColours g
    let generated := NonHamiltonicity.generate? (RegisteredInputs.edgeB d) d.n
    IO.println (Json.mkObj [("tree_equal", toJson (generated == some t)),
      ("rewritten_accepted", toJson (validB rewritten)), ("unchanged", toJson (rewritten == g))]).compress
    return
  unless mode == "graph" do throw (IO.userError "unknown observation")
  let rows := Compression.ContractionScan.checkedRows (ProductionRows.kernel (productions g)) g
  IO.println (Json.mkObj [("nodes",toJson t.nodeCount),("vertices",toJson g.NODES.length),
    ("edges",toJson g.EDGES.length),("ancestors",toJson g.PATHS.length),
    ("productions",toJson (productions g).length),("routes",toJson (Size.routeCount ⟨g,rows⟩))]).compress
