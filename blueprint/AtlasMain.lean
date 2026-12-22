import VersoManual
import VersoBlueprint.PreviewManifest
import Atlas.Blueprint

open Verso Doc
open Verso.Genre Manual

def main (args : List String) : IO UInt32 := do
  Informal.PreviewManifest.manualMainWithSharedPreviewManifest
    (%doc Atlas.Blueprint)
    args
    (config := { extraCss := { .mk (← IO.FS.readFile "statements.css") } })
    (extensionImpls := by exact extension_impls%)
