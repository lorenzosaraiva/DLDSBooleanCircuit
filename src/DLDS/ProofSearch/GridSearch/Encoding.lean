import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.Ring
import DLDS.Flow.Grid.Branching


namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic.BranchingGrid

def firstSet {n : Nat} (bits : Fin n → Bool) : Option (Fin n) :=
  (List.finRange n).find? bits

def oneHot {n : Nat} (index : Option (Fin n)) : Fin n → Bool :=
  fun i => decide (index = some i)

theorem find_single {α : Type} [DecidableEq α] (x : α) (xs : List α)
    (member : x ∈ xs) :
    xs.find? (fun y => decide (x = y)) = some x := by
  induction xs with
  | nil => simp at member
  | cons a rest ih =>
    by_cases same : x = a
    · subst a; simp
    · have later : x ∈ rest := (List.mem_cons.mp member).resolve_left same
      simpa [List.find?_cons, same] using ih later

@[simp] theorem firstSet_oneHot {n : Nat} (index : Option (Fin n)) :
    firstSet (oneHot index) = index := by
  cases index with
  | none => simp [firstSet, oneHot]
  | some i =>
    change (List.finRange n).find? (fun j => decide (some i = some j)) = some i
    simpa only [Option.some.injEq] using find_single i (List.finRange n) (List.mem_finRange i)

structure Fields (n K : Nat) where
  tag : Fin 6 → Bool
  source : Fin K → Bool
  minor : Fin K → Bool
  target : Fin K → Bool
  antecedent : Fin n → Bool
  conclusion : Fin n → Bool


def decodeFields {n K : Nat} (fields : Fields n K) : BranchInstruction n K :=
  match (firstSet fields.tag).map Fin.val, firstSet fields.source,
      firstSet fields.minor, firstSet fields.target,
      firstSet fields.antecedent, firstSet fields.conclusion with
  | some 1, some a, _, _, _, _ => .stop a
  | some 2, some a, _, some b, _, _ => .move a b
  | some 3, some a, _, some b, _, _ => .fork a b
  | some 4, some a, _, some b, some c, some d => .intro a b c d
  | some 5, some a, some b, some c, _, some d => .elim a b c d
  | _, _, _, _, _, _ => .idle


def rowWidth (n K : Nat) : Nat := 6 + (K + (K + (K + (n + n))))
def width (n height K : Nat) : Nat := height * rowWidth n K

def joinBits {a b : Nat} (left : Fin a → Bool) (right : Fin b → Bool) :
    Fin (a + b) → Bool := Fin.addCases left right

def leftBits {a b : Nat} (bits : Fin (a + b) → Bool) : Fin a → Bool :=
  fun i => bits (Fin.castAdd b i)

def rightBits {a b : Nat} (bits : Fin (a + b) → Bool) : Fin b → Bool :=
  fun i => bits (Fin.natAdd a i)

@[simp] theorem leftBits_joinBits {a b : Nat} (l : Fin a → Bool) (r : Fin b → Bool) :
    leftBits (joinBits l r) = l := by
  funext i; simp [leftBits, joinBits]

@[simp] theorem rightBits_joinBits {a b : Nat} (l : Fin a → Bool) (r : Fin b → Bool) :
    rightBits (joinBits l r) = r := by
  funext i; simp [rightBits, joinBits]

def packFields {n K : Nat} (f : Fields n K) : Fin (rowWidth n K) → Bool :=
  joinBits f.tag (joinBits f.source (joinBits f.minor
    (joinBits f.target (joinBits f.antecedent f.conclusion))))

def unpackFields {n K : Nat} (bits : Fin (rowWidth n K) → Bool) : Fields n K :=
  ⟨leftBits bits, leftBits (rightBits bits), leftBits (rightBits (rightBits bits)),
    leftBits (rightBits (rightBits (rightBits bits))),
    leftBits (rightBits (rightBits (rightBits (rightBits bits)))),
    rightBits (rightBits (rightBits (rightBits (rightBits bits))))⟩

@[simp] theorem unpackFields_packFields {n K : Nat} (f : Fields n K) :
    unpackFields (packFields f) = f := by
  cases f; simp [unpackFields, packFields]

abbrev Register (n height K : Nat) := Fin (width n height K) → Bool


def decode {n height K : Nat} (bits : Register n height K) :
    OccurrenceAssignment n height K := fun row =>
  decodeFields (unpackFields (fun column => bits (finProdFinEquiv (row, column))))


theorem width_closed (n height K : Nat) :
    width n height K = height * (6 + 3 * K + 2 * n) := by
  unfold width rowWidth
  ring


end DLDS.ProofSearch.GridSearch
