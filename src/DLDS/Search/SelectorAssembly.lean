import DLDS.Search.SelectorCells


namespace DLDS.Search.ReadingOracle

open DLDS.Search.Circuit DLDS.Search.Circuit.Shared DLDS.Search.Circuit.Permitted
open DLDS.Search.SelectorRegister


/-- Semantics of the same finite dependency tree with a false field at a missing premise. -/
def cellValues {b : Nat} (w : Nat) (step : (Fin (2+2*w) → Bool) → (Fin b → Bool) → (Fin b → Bool) → Fin b → Bool)
    (input : DLDS.Search.Circuit.Bits) : Nat → Nat → Fin b → Bool
  | 0,_ => fun _ => false
  | h+1,off =>
    let start := off+(2+2*w)
    step (fun j => input (off+j)) (cellValues w step input h start)
      (cellValues w step input h (start+registerWidth h w))


/-- Read a finite external register as an infinite stream padded with false. -/
def inputLink {n k} (wires : Fin k → Fin n) (i : Nat) : Option Nat :=
  if h : i < k then some (wires ⟨i,h⟩).val else none

/-- Every external reference points to an input wire. -/
theorem inputLink_scope {n k} (wires : Fin k → Fin n) (i) : InScope n (inputLink wires i) := by
  unfold inputLink
  split <;> simp [InScope]


end DLDS.Search.ReadingOracle

