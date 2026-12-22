import VersoBlueprint
import Lean.Util.FoldConsts

namespace Atlas

open Lean Informal

/-- Project references in Lean types and bodies onto the blocks that own the declarations.
VersoBlueprint uses the two dependency lists for its summary and graph. -/
def collectDependencies : Elab.Command.CommandElabM Unit := do
  let env ← getEnv
  let state := Informal.Environment.informalExt.getState env
  let mut owner : NameMap Name := {}
  for (label, node) in state.data.toArray do
    let some (.external decls) := node.code | continue
    for decl in decls do
      if owner.contains decl.canonical then
        throwError "Repeated blueprint declaration {decl.canonical}"
      owner := owner.insert decl.canonical label
  let mut data := state.data
  for (label, node) in state.data.toArray do
    let some (.external decls) := node.code | continue
    let mut statement : NameSet := {}
    let mut proof : NameSet := {}
    for decl in decls do
      let some info := env.find? decl.canonical
        | throwError "Missing blueprint declaration {decl.canonical}"
      for used in info.type.getUsedConstants do
        if let some dep := owner.get? used then
          if dep != label then statement := statement.insert dep
      if let some body := info.value? then
        for used in body.getUsedConstants do
          if let some dep := owner.get? used then
            if dep != label then
              if let .thmInfo _ := info then proof := proof.insert dep
              else statement := statement.insert dep
    let stmt := node.statement.map fun s => { s with deps := statement.toArray }
    let prf := if proof.isEmpty then node.proof else
      some { node.proof.getD { stx := .missing } with deps := proof.toArray }
    data := data.insert label { node with statement := stmt, proof := prf }
  Informal.Environment.modify fun s => { s with data }

end Atlas
