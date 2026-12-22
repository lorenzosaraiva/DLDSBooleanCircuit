import DLDS.Graph.DeductionGraph
import DLDS.Search.Circuit.Shared.Program

 

section
namespace DLDS.Search.Circuit.Permitted
open Shared

def cleanInput {n : Nat} (data : Bits) : Bits := fun i => if i < n then data i else false
def inputTarget {n : Nat} (program : Program n) (data : Bits) (target : Bool) : Bits :=
  Function.update (cleanInput (n := n) data) program.target target

theorem cleanInput_clean {n : Nat} (data : Bits) : ∀ i, n ≤ i → cleanInput (n := n) data i = false := by
  intro i hi
  simp [cleanInput,Nat.not_lt.mpr hi]

theorem program_xor {n : Nat} (program : Program n) (data : Bits) (target : Bool) :
    eval program.oracle (inputTarget program data target) =
      inputTarget program data (target ^^ program.value (cleanInput (n := n) data)) := by
  have fresh : program.target ∉ support program.code.compile := by
    intro member
    obtain ⟨gate,contained,own⟩ := List.mem_flatMap.mp member
    have := (program.code.bounds gate contained).2 _ own
    simp only [Program.target] at *
    omega
  have separate : program.output.val ≠ program.target := by
    have := program.output.isLt
    simp only [Program.target]
    omega
  rw [Program.oracle,compute_copy_uncompute _ _ _ _ (Ne.symm separate) fresh]
  simp only [inputTarget,Function.update_self,eval_update _ _ _ _ fresh,
    Function.update_of_ne separate,program.code.correct _ (cleanInput_clean data),Function.update_idem]
  rfl


end DLDS.Search.Circuit.Permitted

end
section

namespace DLDS.Search.Circuit.Permitted

structure Metadata where
  graph : Graph
  keys : List Vertex


end DLDS.Search.Circuit.Permitted

end
