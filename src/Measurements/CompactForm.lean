import Measurements.CensusShapes
import DLDS.Compression.CompactForm.Geometry

 

namespace Measurements.CompactForm
open Lean DLDS DLDS.Flow DLDS.Compression DLDS.Encoding.BitCost

def observe (data : System.FilePath) (series key : String) : IO Unit := do
  let t ← match series with
    | "sharing" => pure (Size.SharingFamily.tree (← IO.ofExcept (key.toNat?.elim (.error key) Except.ok)))
    | "chain" => pure (RegisteredInputs.TwoChains.cross (← IO.ofExcept (key.toNat?.elim (.error key) Except.ok)))
    | _ => do
      let [kind,stem] := key.splitOn "-" | throw (IO.userError key)
      if kind=="five" then savedTree data key kind stem
      else
        let some (_,_,name) := instanceKeys.find? (fun r => r.2.1==stem) | throw (IO.userError key)
        savedTree data key kind name
  let input ← IO.mkRef t
  let start ← IO.monoNanosNow
  let result ← IO.mkRef (ContractionScan.runTree (← input.get))
  let stop ← IO.monoNanosNow
  let r ← result.get
  let g := (Output.exportState r.state).graph
  let h := Compact.graphOf g
  let mut fields := [("nodes",toJson t.nodeCount),("compression_ns",toJson (stop-start)),
    ("vertices",toJson h.NODES.length),("edges",toJson h.EDGES.length),("ancestors",toJson h.PATHS.length)]
  if series=="census" then
    fields := fields ++ [("events",toJson (r.events.map fun e => (if e.phase == .mue then "mue" else "mde",e.left,e.right,e.name)))]
  if series != "census" || key.startsWith "registered-" then
    let productionList := productions h
    let p : DLDS.Package := ⟨h,productionList,⟨h,Kernel.computedRows (ProductionRows.kernel productionList) h (Routes.stdFuel h)⟩⟩
    let c := p.certificate
    let bits := Cost.graph h + Cost.certificate c
    fields := fields ++ [("routes",toJson (Size.routeCount c)),("longest",toJson (longestRow c)),("bits",toJson bits)]
    if series == "chain" then
      let f := Size.Witness.filtered (Size.Witness.originalKeepFrom (Size.Witness.zeroAction t)) productionList h
      fields := fields ++ [("filtered_routes",toJson (Size.routeCount f)),("filtered_longest",toJson (longestRow f)),
        ("filtered_accepted",toJson (Size.Witness.checkGoal t.conclusion ⟨h,productionList,f⟩))]
    if key.startsWith "registered-" then
      let length := longestRow c
      let some (v,row) := c.rows.find? (fun x => x.2.length==length) | throw (IO.userError "no row")
      let nd := (row.map Prod.fst).eraseDups.length
      let nw := (row.map Prod.snd).eraseDups.length
      let pos := (Positions.positions h).length
      let calls := callsAt 314159265 pos
      unless calls == callsAt 314159266 pos do throw (IO.userError "ambiguous call count")
      fields := fields ++ [("entries",toJson productionList.length),("positions",toJson pos),
        ("index_bits",toJson (Search.BinarySelector.selectorWidth h)),("calls",toJson calls),
        ("route_tests",toJson (routeTestCount h productionList c)),("checker_steps",toJson (Costed.checkerRun false p).2),
        ("row_vertex",toJson v.NUMBER),("dependencies",toJson nd),("words",toJson nw),
        ("product",toJson (row.eraseDups.length==nd*nw))]
  IO.println (Json.mkObj fields).compress

end Measurements.CompactForm
