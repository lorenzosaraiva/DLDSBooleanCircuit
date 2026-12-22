import DLDS.Search.Circuit.CombinedPrograms.Oracle

namespace DLDS.Search.Circuit.Shared

/-- Primitive gates needed to realize a resolved Boolean instruction on a fresh wire. -/
def Step.gateCount {n : Nat} : Step n → Nat
  | .constant b => if b then 1 else 0
  | .copy _ => 1
  | .neg _ => 2
  | .conj _ _ => 1

theorem Step.gateCount_eq {n : Nat} (s : Step n) : s.gateCount = s.compile.length := by
  cases s with
  | constant b => cases b <;> rfl
  | copy => rfl
  | neg => rfl
  | conj a b => simp only [Step.compile,Step.gateCount]; split <;> rfl

/-- Fold the emitted instructions, using the assembler's bounds check at each address. -/
def countInstructions (base : Nat) (total : Nat) : List Instruction → Nat
  | [] => total
  | head :: tail => countInstructions (base + 1) (total + (head.resolve base).gateCount) tail

theorem countInstructions_eq (xs : List Instruction) (base total : Nat) :
    countInstructions base total xs = total + (assemble base xs).compile.length := by
  induction xs generalizing base total with
  | nil => simp [countInstructions,assemble,Sequence.compile]
  | cons x xs ih =>
    simp only [countInstructions,ih,assemble,Sequence.compile,List.length_append,Step.gateCount_eq]
    omega

end DLDS.Search.Circuit.Shared

namespace DLDS.Flow.Circuit
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared DLDS.Search.Circuit.Permitted

/-- Count compute, target flip and uncompute from the Boolean instructions. -/
def gateCount {F} (l : Layout F) (g : Graph) (tb : DLDS.Flow.ProductionRows.ProductionEntries) : Nat :=
  let store := ((component l g tb).build #[]).2
  2 * countInstructions l.inputs 0 store.toList + 1

/-- Each Boolean instruction introduces one work wire, followed by the target. -/
def wireCount {F} (l : Layout F) (g : Graph) (tb : DLDS.Flow.ProductionRows.ProductionEntries) : Nat :=
  l.inputs + ((component l g tb).build #[]).2.size + 1

theorem gateCount_eq {F} (l : Layout F) (g : Graph) (tb : DLDS.Flow.ProductionRows.ProductionEntries) :
    gateCount l g tb = (program l g tb).oracle.length := by
  simp only [gateCount,countInstructions_eq,Nat.zero_add,program,Component.program,Program.oracle,
    List.length_append,List.length_cons,List.length_nil,inverse,List.length_reverse]
  omega

theorem wireCount_eq {F} (l : Layout F) (g : Graph) (tb : DLDS.Flow.ProductionRows.ProductionEntries) :
    wireCount l g tb = (program l g tb).wires := by
  simp [wireCount,program,Component.program,Program.wires]

end DLDS.Flow.Circuit
