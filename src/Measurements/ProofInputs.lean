import Measurements.GraphFields
import Measurements.CensusShapes
import DLDS.Compression.ContractionScan.Sharing

 

namespace Measurements.ProofInputs
open Lean DLDS.Compression DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow
open Measurements.GraphInputs Measurements.GraphCompression

def loadTree (data : System.FilePath) (series key : String) : IO DLDS.NaturalDeduction.Tree := do
  let parameter : IO Nat := IO.ofExcept (key.toNat?.elim (.error key) Except.ok)
  match series with
  | "named" => IO.ofExcept ((namedTrees.lookup key).elim (.error key) Except.ok)
  | "sharing" => return DLDS.Size.SharingFamily.tree (← parameter)
  | "chain" => return RegisteredInputs.TwoChains.cross (← parameter)
  | "clique" => return DLDS.NonHamiltonicity.GraphProof.CliqueIsolate.tree (← parameter)
  | _ =>
    let [kind,stem] := key.splitOn "-" | throw (IO.userError key)
    if kind=="five" then return ← savedTree data key kind stem
    let some (_,_,name) := instanceKeys.find? (fun r => r.2.1==stem) | throw (IO.userError key)
    savedTree data key kind name

end Measurements.ProofInputs
