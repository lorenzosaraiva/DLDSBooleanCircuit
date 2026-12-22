import Lake
open Lake DSL

require DLDSBooleanCircuit from ".."
require verso from ".lake/packages/versoCompat"
require VersoBlueprint from ".lake/packages/VBlueprint"

package ProofAtlas where
  precompileModules := false
  leanOptions := #[⟨`experimental.module, true⟩]

@[default_target]
lean_lib Atlas
lean_exe «blueprint-gen» where
  root := `AtlasMain
