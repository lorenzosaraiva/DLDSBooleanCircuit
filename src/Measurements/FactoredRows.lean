import Measurements.ChainFields
import DLDS.Flow.FactoredCertificate.Consequences
import DLDS.Compression.ContractionScan.Sharing
import DLDS.Compression.ContractionScan.Clique
import DLDS.Compression.CompactForm.Geometry

namespace Measurements.FactoredRows
open Lean DLDS DLDS.Flow DLDS.Size DLDS.Compression
open DLDS.Flow.FactoredCertificate

/-- Only pairs present in an ancestral record can have nonzero multiplicity. -/
def maximumWords (g : Graph) : Nat :=
  let pairs := (g.PATHS.map fun a => (a.START,a.END)).eraseDups
  (pairs.map fun (u,v) => (ColouredGraphSize.pathsAt g u v).card).foldl max 0

def observe (t : NaturalDeduction.Tree) (g : Graph) (stored : Option Certificate)
    (origin : String) : IO Unit := do
  let xs := productions g
  let k := ProductionRows.kernel xs
  let positions := Positions.positions g
  let usable := stored.filter fun c => c.graph == g && positions.all (Positions.check k g c)
  let c := match usable with | some c => c | none => ⟨g, ContractionScan.checkedRows k g⟩
  let f := factor c
  let rows := f.rows.map Prod.snd
  let blocks := rows.flatten
  let depBits := fun (d : Routes.Dep) => (Encoding.BitCost.list Encoding.BitCost.formula).encode d |>.length
  let pathBits := fun (w : Routes.ColourPath) => (Encoding.BitCost.list Encoding.BitCost.natural).encode w |>.length
  let fullBitsD := (c.rows.flatMap fun e => e.2.map fun q => depBits q.1).sum
  let fullBitsP := (c.rows.flatMap fun e => e.2.map fun q => pathBits q.2).sum
  let checkResult := positions.all (FactoredCertificate.check xs g f)
  IO.println (Json.mkObj [
    ("origin", toJson origin), ("savedCertificate", toJson usable.isSome),
    ("nodes", toJson t.nodeCount), ("treeHeight",toJson t.height), ("height",toJson (GraphSymbolSize.h g)),
    ("formulas",toJson (GraphSymbolSize.m g)), ("vertices",toJson g.NODES.length),
    ("edges",toJson g.EDGES.length), ("ancestors",toJson g.PATHS.length), ("mu",toJson (maximumWords g)),
    ("muRewritten",toJson (maximumWords (rewriteColours g))),("routes",toJson (routeCount c)),
    ("entries",toJson (entries f)),("blocks",toJson blocks.length),
    ("maxRoutes",toJson (longestRow c)),("maxEntries",toJson ((rows.map rowEntries).foldl max 0)),
    ("ordinary",toJson (positions.all (Positions.check k g c))),("passed",toJson checkResult),
    ("expandedOrderPass",toJson (positions.all (Positions.check k g (expand f)))),
    ("fullDepBits",toJson fullBitsD),("fullPathBits",toJson fullBitsP),
    ("depBits",toJson ((blocks.flatMap fun b => b.dependencies.map depBits).sum)),
    ("pathBits",toJson ((blocks.flatMap fun b => b.paths.map pathBits).sum))]).compress

def run (args : List String) : IO Unit := do
  let [series,key] := args | throw (IO.userError "expected series and key")
  let data : System.FilePath := "inputs"
  let k := key.toNat?.getD 0
  match series with
  | "registered" =>
    let (t,p) ← instanceInput data key
    observe t p.graph (some p.certificate) "saved state"
  | "sharing" =>
    unless k ≤ 5 do throw (IO.userError "sharing parameter")
    let t := Size.SharingFamily.tree k
    observe t (Output.execute k).state.graph none "completed sharing state"
  | "chain" =>
    let json ← readJson (data / "two-chains.json")
    let records ← IO.ofExcept json.getArr?
    let some j := records.toList.find? (fun j => (j.getObjValAs? Nat "m").toOption == some k)
      | throw (IO.userError "unknown chain parameter")
    let t := RegisteredInputs.TwoChains.cross k
    let s ← GraphInputs.chainState t j
    observe t s.graph none "saved chain fields"
  | "clique" =>
    unless k ≤ 3 do throw (IO.userError "clique parameter")
    let t := NonHamiltonicity.GraphProof.CliqueIsolate.tree k
    let (t',p) ← instanceInput data "K2_K1"
    unless (HorizontalCompressionInput.ndTreeToGraph t) == (HorizontalCompressionInput.ndTreeToGraph t') do
      throw (IO.userError "stored tree differs")
    observe t p.graph (some p.certificate) "saved matching registered tree"
  | _ => throw (IO.userError "unknown series")
end Measurements.FactoredRows
