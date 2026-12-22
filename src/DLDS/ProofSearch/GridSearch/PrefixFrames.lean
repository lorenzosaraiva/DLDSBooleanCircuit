import DLDS.ProofSearch.GridSearch.Assembly
import DLDS.ProofSearch.GridSearch.Prefix

 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic DLDS.Flow.Semantic.BranchingGrid DLDS.Search.Circuit DLDS.Search.Circuit.Shared

theorem initial_projection_level (fs : List Formula) (K left right : Nat) (error : Bool) :
    projection (initialState fs K left) error = projection (initialState fs K right) error := by
  have slots : (fun c => project (initialState fs K left c)) =
      (fun c => project (initialState fs K right c)) := by
    funext c
    simp only [initialState]
    split <;> rfl
  unfold projection
  rw [slots]

theorem prefix_rows_map {h j : Nat} (bound : j ≤ h) {α : Type} (f : Fin h → α) :
    ((List.finRange h).take j).map f = List.ofFn (fun r : Fin j => f (Fin.castLE bound r)) := by
  apply List.ext_getElem
  · simp [bound]
  · intro i hi hj
    simp

def prefixFrame (fs : List Formula) (h K j : Nat) : Frame fs.length K (width fs.length h K) :=
  runFrames fs h K ((List.finRange h).take j) (initialFrame fs h K)

theorem prefixFrame_value (fs : List Formula) (h K j : Nat) (bound : j ≤ h) (bits : Bits) :
    let result := evalOccurrence fs j K (takeAssignment (decode (fun i => bits i.val)) j bound)
    (prefixFrame fs h K j).value bits = projection result.state result.error := by
  have rep := (initialFrame_value fs h K bits).trans
    (initial_projection_level fs K h j (decide (K < fs.length)))
  have correct := runFrames_correct fs h K ((List.finRange h).take j)
    (initialFrame fs h K) bits 0 j (initialState fs K j) (decide (K < fs.length))
    (initial_invariant fs K j) rep
  rw [prefix_rows_map bound] at correct
  exact correct

theorem materialize_extends {n K base : Nat} (code : Store)
    (fields : Fin (stateWidth n K) → Expr (base+code.size)) :
    Extends code (materialize code fields).code :=
  (vector_correct base _ fields code (Nat.le_refl _) (fun _ => false)).1

theorem advance_extends (fs : List Formula) (h K : Nat) (row : Fin h)
    (frame : Frame fs.length K (width fs.length h K)) :
    Extends frame.code (advance fs h K row frame).code :=
  materialize_extends _ _

theorem runFrames_extends (fs : List Formula) (h K : Nat) (rows : List (Fin h))
    (frame : Frame fs.length K (width fs.length h K)) :
    Extends frame.code (runFrames fs h K rows frame).code := by
  induction rows generalizing frame with
  | nil => exact Extends.refl _
  | cons row rest ih => exact (advance_extends fs h K row frame).trans (ih _)

theorem runFrames_append (fs : List Formula) (h K : Nat) (rows rest : List (Fin h))
    (frame : Frame fs.length K (width fs.length h K)) :
    runFrames fs h K (rows++rest) frame =
      runFrames fs h K rest (runFrames fs h K rows frame) := by
  induction rows generalizing frame with
  | nil => rfl
  | cons row rows ih => exact ih _

theorem prefixFrame_extends (fs : List Formula) (h K j : Nat) :
    Extends (prefixFrame fs h K j).code (finalFrame fs h K).code := by
  have splitRows := List.take_append_drop j (List.finRange h)
  unfold finalFrame
  rw [← splitRows, runFrames_append]
  exact runFrames_extends fs h K _ _

def savedFields (fs : List Formula) (h K j : Nat) :
    Fin (stateWidth fs.length K) → Expr (width fs.length h K+(finalFrame fs h K).code.size) :=
  let frame := prefixFrame fs h K j
  fun i => .bit ⟨frame.wires i,
    lt_of_lt_of_le ((prefixFrame fs h K j).bounded i)
      (Nat.add_le_add_left (prefixFrame_extends fs h K j).size_le _)⟩

theorem savedFields_value (fs : List Formula) (h K j : Nat) (bound : j ≤ h) (bits : Bits)
    (i : Fin (stateWidth fs.length K)) :
    (savedFields fs h K j i).value (memory (width fs.length h K) (finalFrame fs h K).code bits) =
      projection (evalOccurrence fs j K (takeAssignment (decode (fun x => bits x.val)) j bound)).state
        (evalOccurrence fs j K (takeAssignment (decode (fun x => bits x.val)) j bound)).error i := by
  change memory _ _ bits ((prefixFrame fs h K j).wires i) = _
  rw [(prefixFrame_extends fs h K j).stable _ bits _ ((prefixFrame fs h K j).bounded i)]
  exact congrFun (prefixFrame_value fs h K j bound bits) i
end DLDS.ProofSearch.GridSearch
