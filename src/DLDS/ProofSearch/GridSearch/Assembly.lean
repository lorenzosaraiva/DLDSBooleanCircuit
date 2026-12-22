import DLDS.ProofSearch.GridSearch.Row
import DLDS.Search.Circuit.Shared.Registers

 

section
namespace DLDS.Search.Circuit.Shared

theorem Sequence.correct_work {n : Nat} (code : Sequence n) (state : Bits)
    (clean : ∀ wire, n ≤ wire → wire < n + code.length → state wire = false) :
    eval code.compile state = code.run state := by
  induction code generalizing state with
  | nil => rfl
  | @cons n head tail ih =>
    have first : state n = false := clean n (by omega) (by simp [Sequence.length])
    rw [Sequence.compile, eval_append, head.correct state first]
    apply ih
    intro wire lower upper
    have different : wire ≠ n := by omega
    simp only [Function.update_of_ne different]
    apply clean wire (by omega)
    simpa only [Sequence.length, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using upper

theorem Program.target_fresh {n : Nat} (program : Program n) :
    program.target ∉ support program.code.compile := by
  intro member
  obtain ⟨gate, contained, own⟩ := List.mem_flatMap.mp member
  have := (program.code.bounds gate contained).2 _ own
  simp only [Program.target] at *
  omega

/-- An arbitrary target bit is XORed; the input register and every work wire
are restored. Only the computation segment is required to start at zero. -/
theorem Program.oracle_xor {n : Nat} (program : Program n) (state : Bits)
    (clean : ∀ wire, n ≤ wire → wire < program.target → state wire = false) :
    eval program.oracle state =
      Function.update state program.target (state program.target ^^ program.value state) := by
  rw [Program.oracle, compute_copy_uncompute _ _ _ _ _ program.target_fresh,
    program.code.correct_work state clean]
  rfl


end DLDS.Search.Circuit.Shared

end
section
namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic DLDS.Flow.Semantic.BranchingGrid DLDS.Search.Circuit
open DLDS.Search.Circuit.Shared

abbrev slotWidth (n : Nat) := (n+n) + 1
abbrev stateWidth (n K : Nat) := K * slotWidth n + 1

def slotFields {n : Nat} {α : Type} (s : Slot n α) : Fin (slotWidth n) → α :=
  Fin.cases s.live (Fin.addCases s.formula s.dependency)

def fieldsSlot {n : Nat} {α : Type} (fields : Fin (slotWidth n) → α) : Slot n α :=
  ⟨fields 0, fun i => fields (Fin.castAdd n i).succ, fun i => fields (Fin.natAdd n i).succ⟩

theorem fieldsSlot_slotFields {n : Nat} {α : Type} (s : Slot n α) :
    fieldsSlot (slotFields s) = s := by
  cases s; simp only [fieldsSlot, slotFields, Fin.cases_zero, Fin.cases_succ, Fin.addCases_left, Fin.addCases_right]


def stateFields {n K : Nat} {α : Type} (slots : Fin K → Slot n α) (error : α) :
    Fin (stateWidth n K) → α :=
  Fin.cases error (fun i => let pair := finProdFinEquiv.symm i
                           slotFields (slots pair.1) pair.2)

def fieldsState {n K : Nat} {α : Type} (fields : Fin (stateWidth n K) → α) : Fin K → Slot n α :=
  fun k => fieldsSlot (fun i => fields (finProdFinEquiv (k,i)).succ)

theorem fieldsState_stateFields {n K : Nat} {α : Type} (slots : Fin K → Slot n α) (error : α) :
    fieldsState (stateFields slots error) = slots := by
  funext k
  simp only [fieldsState, stateFields, Fin.cases_succ, Equiv.symm_apply_apply]
  exact fieldsSlot_slotFields (slots k)

def projection {n K : Nat} (state : BranchState n K) (error : Bool) : Fin (stateWidth n K) → Bool :=
  stateFields (fun i => project (state i)) error

def symbolicState {n K scope : Nat} (fields : Fin (stateWidth n K) → Expr scope) :
    Fin K → Slot n (Expr scope) := fieldsState fields

theorem symbolicState_represents {n K scope : Nat} (fields : Fin (stateWidth n K) → Expr scope)
    (bits : Bits) (state : BranchState n K) (error : Bool)
    (h : ∀ i, (fields i).value bits = projection state error i) :
    Represents (symbolicState fields) bits state := by
  intro k
  have eq : (fun i => (fields i).value bits) = projection state error := funext h
  have recovered := congrArg (fun f => fieldsState f k) eq
  dsimp only at recovered
  rw [projection, fieldsState_stateFields] at recovered
  exact recovered

/-- Splits a row of expressions into the six tag selectors, three carrier selector blocks and two formula selector blocks. -/
def symbolicRow {n K scope : Nat} (fields : Fin (rowWidth n K) → Expr scope) : Row n K scope :=
  ⟨fun i => fields (Fin.castAdd (K+(K+(K+(n+n)))) i),
   fun i => fields (Fin.natAdd 6 (Fin.castAdd (K+(K+(n+n))) i)),
   fun i => fields (Fin.natAdd 6 (Fin.natAdd K (Fin.castAdd (K+(n+n)) i))),
   fun i => fields (Fin.natAdd 6 (Fin.natAdd K (Fin.natAdd K (Fin.castAdd (n+n) i)))),
   fun i => fields (Fin.natAdd 6 (Fin.natAdd K (Fin.natAdd K (Fin.natAdd K (Fin.castAdd n i))))),
   fun i => fields (Fin.natAdd 6 (Fin.natAdd K (Fin.natAdd K (Fin.natAdd K (Fin.natAdd n i)))))⟩

theorem symbolicRow_value {n K scope : Nat} (fields : Fin (rowWidth n K) → Expr scope) (bits : Bits) :
    (symbolicRow fields).value bits = unpackFields (fun i => (fields i).value bits) := rfl

structure Frame (n K base : Nat) where
  code : Store
  wires : Fin (stateWidth n K) → Nat
  bounded : ∀ i, wires i < base + code.size

def frameFields {n K base : Nat} (frame : Frame n K base) :
    Fin (stateWidth n K) → Expr (base + frame.code.size) :=
  fun i => .bit ⟨frame.wires i, frame.bounded i⟩

def Frame.value {n K base : Nat} (frame : Frame n K base) (bits : Bits) :
    Fin (stateWidth n K) → Bool :=
  fun i => memory base frame.code bits (frame.wires i)

def materialize {n K base : Nat} (code : Store)
    (fields : Fin (stateWidth n K) → Expr (base + code.size)) : Frame n K base :=
  let result := vector base (stateWidth n K) fields code
  ⟨result.2, result.1, (vector_correct base _ fields code (Nat.le_refl _) (fun _ => false)).2.1⟩

theorem materialize_value {n K base : Nat} (code : Store)
    (fields : Fin (stateWidth n K) → Expr (base + code.size)) (bits : Bits) (i : Fin (stateWidth n K)) :
    (materialize code fields).value bits i = (fields i).value (memory base code bits) :=
  (vector_correct base _ fields code (Nat.le_refl _) bits).2.2 i

theorem memory_input (base : Nat) (code : Store) (bits : Bits) (wire : Nat) (inside : wire < base) :
    memory base code bits wire = bits wire :=
  (assemble base code.toList).preserves_before bits wire inside

def inputRow (n h K : Nat) (row : Fin h) (code : Store) : Row n K (width n h K + code.size) :=
  symbolicRow (fun i => .bit ⟨(finProdFinEquiv (row,i)).val,
    Nat.lt_of_lt_of_le (finProdFinEquiv (row,i)).isLt (Nat.le_add_right _ _)⟩)

theorem inputRow_value (n h K : Nat) (row : Fin h) (code : Store) (bits : Bits) :
    (inputRow n h K row code).value (memory (width n h K) code bits) =
      unpackFields (fun i => bits (finProdFinEquiv (row,i)).val) := by
  rw [inputRow, symbolicRow_value]
  congr 1
  funext i
  exact memory_input _ _ _ _ (finProdFinEquiv (row,i)).isLt

def advance (fs : List Formula) (h K : Nat) (row : Fin h) (frame : Frame fs.length K (width fs.length h K)) :
    Frame fs.length K (width fs.length h K) :=
  let result := rowExpressions fs (inputRow fs.length h K row frame.code)
    (symbolicState (frameFields frame))
  materialize frame.code (stateFields result.slots ((frameFields frame 0).disj result.error))

theorem stateFields_value {n K scope : Nat} (slots : Fin K → Slot n (Expr scope)) (error : Expr scope)
    (bits : Bits) :
    (fun i => (stateFields slots error i).value bits) =
      stateFields (fun k => denotes bits (slots k)) (error.value bits) := by
  funext i
  refine Fin.cases ?_ (fun j => ?_) i
  · rfl
  · dsimp only [stateFields, Fin.cases_succ]
    generalize finProdFinEquiv.symm j = pair
    rcases pair with ⟨k, f⟩
    refine Fin.cases ?_ (fun x => ?_) f
    · rfl
    · refine Fin.addCases (fun a => ?_) (fun a => ?_) x <;> simp only [slotFields, denotes, Slot.map, Fin.cases_succ, Fin.addCases_left, Fin.addCases_right]

theorem advance_correct (fs : List Formula) (h K depth level : Nat) (row : Fin h)
    (frame : Frame fs.length K (width fs.length h K)) (bits : Bits)
    (state : BranchState fs.length K) (error : Bool)
    (valid : StateInvariant fs depth state) (rep : frame.value bits = projection state error) :
    let instruction := decode (fun i => bits i.val) row
    let step := executeInstruction fs level state instruction
    (advance fs h K row frame).value bits = projection step.state (error || step.error) := by
  have prior (i : Fin (stateWidth fs.length K)) :
      (frameFields frame i).value (memory (width fs.length h K) frame.code bits) = projection state error i :=
    congrFun rep i
  have stateRep := symbolicState_represents (frameFields frame) (memory (width fs.length h K) frame.code bits) state error prior
  have correct := row_correct fs level state (symbolicState (frameFields frame))
    (inputRow fs.length h K row frame.code) (memory (width fs.length h K) frame.code bits) valid stateRep
  rw [inputRow_value] at correct
  change StepRepresents _ _ (executeInstruction fs level state (decode (fun i => bits i.val) row)) at correct
  have errorEq : (frameFields frame 0).value (memory (width fs.length h K) frame.code bits) = error := prior 0
  funext i
  rw [advance, materialize_value]
  have all := stateFields_value
    (rowExpressions fs (inputRow fs.length h K row frame.code) (symbolicState (frameFields frame))).slots
    ((frameFields frame 0).disj
      (rowExpressions fs (inputRow fs.length h K row frame.code) (symbolicState (frameFields frame))).error)
    (memory (width fs.length h K) frame.code bits)
  rw [congrFun all i, Expr.value_disj, errorEq, correct.2]
  exact congrArg (fun slots => stateFields slots (error || (executeInstruction fs level state
    (decode (fun i => bits i.val) row)).error) i) (funext correct.1)

def initialFrame (fs : List Formula) (h K : Nat) : Frame fs.length K (width fs.length h K) :=
  materialize #[] (fun i => .constant (projection (initialState fs K h) (decide (K < fs.length)) i))

theorem initialFrame_value (fs : List Formula) (h K : Nat) (bits : Bits) :
    (initialFrame fs h K).value bits = projection (initialState fs K h) (decide (K < fs.length)) := by
  funext i
  rw [initialFrame, materialize_value]
  rfl

def runFrames (fs : List Formula) (h K : Nat) :
    List (Fin h) → Frame fs.length K (width fs.length h K) → Frame fs.length K (width fs.length h K)
  | [], frame => frame
  | row :: rest, frame => runFrames fs h K rest (advance fs h K row frame)

theorem runFrames_correct (fs : List Formula) (h K : Nat) (rows : List (Fin h))
    (frame : Frame fs.length K (width fs.length h K)) (bits : Bits) (depth level : Nat)
    (state : BranchState fs.length K) (error : Bool)
    (valid : StateInvariant fs depth state) (rep : frame.value bits = projection state error) :
    let result := evalProgramList fs level state error (rows.map (decode (fun i => bits i.val)))
    (runFrames fs h K rows frame).value bits = projection result.state result.error := by
  induction rows generalizing depth level state error frame with
  | nil => exact rep
  | cons row rest ih =>
    have next := advance_correct fs h K depth (level-1) row frame bits state error valid rep
    exact ih (advance fs h K row frame) (depth+1) (level-1)
      (executeInstruction fs (level-1) state (decode (fun i => bits i.val) row)).state
      (error || (executeInstruction fs (level-1) state (decode (fun i => bits i.val) row)).error)
      (execute_invariant fs (level-1) state _ valid) next

def finalFrame (fs : List Formula) (h K : Nat) : Frame fs.length K (width fs.length h K) :=
  runFrames fs h K (List.finRange h) (initialFrame fs h K)


end DLDS.ProofSearch.GridSearch

end
