import Mathlib.Data.Fintype.BigOperators
import DLDS.Flow.Routes.ProofSearchWitnesses

 


open DLDS.Flow.Semantic

namespace DLDS.ProofSearch.GridSearch.LevelAssignments.Counting

abbrev CellAddress := Nat × Nat

/-- Lists the path-input cells read by evaluation, retaining repeated accesses. -/
def readCellsFrom {n : Nat} (paths : PathInput) (numLevels : Nat) :
    Nat → List (Token n) → List (GridLayer n) → List CellAddress
  | _, _, [] => []
  | _, _, [_] => []
  | level, tokens, layer :: next :: rest =>
      let evaluated := evaluate_layer layer tokens
      let stepIndex := numLevels - level - 1
      let here := tokens.map fun token => (token.origin_column, stepIndex)
      let nextTokens :=
        propagate_tokens tokens paths level numLevels evaluated.1
      here ++ readCellsFrom paths numLevels (level - 1) nextTokens (next :: rest)

/-- The finite set of routing cells inspected by evaluation of the supplied paths on the formula grid of the given height. -/
def readCells (fs : List Formula) (_goal : Formula) (height : Nat)
    (paths : PathInput) : Finset CellAddress :=
  let layers := DLDS.ProofSearch.GridSearch.InstructionAlphabet.gridFor fs height
  let numLevels := layers.length
  let initial := initialize_tokens (DLDS.ProofSearch.GridSearch.InstructionAlphabet.initialVectorsFor fs) numLevels
  (readCellsFrom paths numLevels (numLevels - 1) initial layers).toFinset





/-- A rectangular carrier cell. -/
abbrev CarrierCell (fs : List Formula) (height : Nat) :=
  Fin fs.length × Fin height

/-- An alphabet symbol is represented by its position in the compiled step alphabet. -/
abbrev AlphabetIndex (fs : List Formula) :=
  Fin (DLDS.ProofSearch.GridSearch.InstructionAlphabet.alphabetFor fs).length

/-- The finite, rectangular Space A carrier. -/
abbrev Assignment (fs : List Formula) (height : Nat) :=
  CarrierCell fs height → AlphabetIndex fs

/-- Decode a finite assignment into the list-of-lists representation consumed by the evaluator. -/
def Assignment.paths {fs : List Formula} {height : Nat}
    (assignment : Assignment fs height) : PathInput :=
  List.ofFn fun column : Fin fs.length =>
    List.ofFn fun step : Fin height =>
      (DLDS.ProofSearch.GridSearch.InstructionAlphabet.alphabetFor fs).get (assignment (column, step))

/-- The read set transported to the finite rectangular carrier. -/
def assignmentReadCells (fs : List Formula) (goal : Formula) (height : Nat)
    (assignment : Assignment fs height) : Finset (CarrierCell fs height) :=
  Finset.univ.filter fun cell =>
    (cell.1.val, cell.2.val) ∈ readCells fs goal height assignment.paths

def readCount (fs : List Formula) (goal : Formula) (height : Nat)
    (assignment : Assignment fs height) : Nat :=
  (assignmentReadCells fs goal height assignment).card

/-- Assignments that agree with `assignment` on every one of its read cells. The unread coordinates are the free coordinates of this orbit. -/
abbrev ReadOrbit (fs : List Formula) (goal : Formula) (height : Nat)
    (assignment : Assignment fs height) :=
  { other : Assignment fs height //
    ∀ cell ∈ assignmentReadCells fs goal height assignment,
      other cell = assignment cell }


/-- The read orbit is equivalent to an arbitrary assignment on the complement
of the read set. -/
def readOrbitEquiv (fs : List Formula) (goal : Formula) (height : Nat)
    (assignment : Assignment fs height) :
    ReadOrbit fs goal height assignment ≃
      (↥(assignmentReadCells fs goal height assignment)ᶜ → AlphabetIndex fs) where
  toFun other cell := other.1 cell.1
  invFun free :=
    ⟨fun cell =>
        if member : cell ∈ assignmentReadCells fs goal height assignment then
          assignment cell
        else
          free ⟨cell, by simpa using member⟩,
      by
        intro cell member
        simp [member]⟩
  left_inv other := by
    apply Subtype.ext
    funext cell
    by_cases member : cell ∈ assignmentReadCells fs goal height assignment
    · simp [member, other.2 cell member]
    · simp [member]
  right_inv free := by
    funext cell
    have notMember : ¬ (cell.1 ∈
        assignmentReadCells fs goal height assignment) := by
      exact Finset.mem_compl.mp cell.2
    simp [notMember]

/-- Counts the level assignments that agree on the read cells by raising the alphabet size to the number of unread cells. -/
theorem _root_.DLDS.ProofSearch.LevelAssignments.readOrbit_card (fs : List Formula) (goal : Formula) (height : Nat)
    (assignment : Assignment fs height) :
    Fintype.card (ReadOrbit fs goal height assignment) =
      (DLDS.ProofSearch.GridSearch.InstructionAlphabet.alphabetFor fs).length ^
        (fs.length * height - readCount fs goal height assignment) := by
  let read := assignmentReadCells fs goal height assignment
  calc
    Fintype.card (ReadOrbit fs goal height assignment) =
        Fintype.card (↥readᶜ → AlphabetIndex fs) :=
      Fintype.card_congr (readOrbitEquiv fs goal height assignment)
    _ = (DLDS.ProofSearch.GridSearch.InstructionAlphabet.alphabetFor fs).length ^ readᶜ.card := by
      simp [AlphabetIndex, Finset.card_compl, CarrierCell]
    _ = (DLDS.ProofSearch.GridSearch.InstructionAlphabet.alphabetFor fs).length ^
        (fs.length * height - readCount fs goal height assignment) := by
      have cardCarrier : Fintype.card (CarrierCell fs height) =
          fs.length * height := by simp [CarrierCell]
      rw [Finset.card_compl, cardCarrier]
      rfl






end DLDS.ProofSearch.GridSearch.LevelAssignments.Counting
