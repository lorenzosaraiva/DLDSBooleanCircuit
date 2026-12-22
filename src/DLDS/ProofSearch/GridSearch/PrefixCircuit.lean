import DLDS.ProofSearch.GridSearch.Marking
import DLDS.ProofSearch.GridSearch.PrefixFrames

 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic DLDS.Flow.Semantic.BranchingGrid DLDS.Search.Circuit DLDS.Search.Circuit.Shared DLDS.Flow.GridCertificateSoundness

def frameAcceptance (fs : List Formula) (goal : Formula) (h K j : Nat) :
    Expr (width fs.length h K+(finalFrame fs h K).code.size) :=
  let fields := savedFields fs h K j
  .conj (.neg (fields 0)) (Expr.any ((List.finRange K).map fun k =>
    acceptanceExpression fs goal (symbolicState fields k)))

theorem frameAcceptance_value (fs : List Formula) (goal : Formula) (h K j : Nat)
    (bound : j ≤ h) (bits : Bits) :
    (frameAcceptance fs goal h K j).value (memory (width fs.length h K) (finalFrame fs h K).code bits) =
      occurrenceMarkedB fs goal j K (takeAssignment (decode (fun i => bits i.val)) j bound) := by
  have all := savedFields_value fs h K j bound bits
  have rep := symbolicState_represents (savedFields fs h K j)
    (memory (width fs.length h K) (finalFrame fs h K).code bits)
    (evalOccurrence fs j K (takeAssignment (decode (fun i => bits i.val)) j bound)).state
    (evalOccurrence fs j K (takeAssignment (decode (fun i => bits i.val)) j bound)).error all
  have err := all 0
  rw [occurrence_marked_compact]
  simp only [frameAcceptance, Expr.value, err, Expr.value_any, List.any_map, Function.comp_def]
  congr 1
  apply List.any_congr rfl
  intro k
  exact acceptanceExpression_value fs goal _ _ _ (rep k)

def prefixExpression (fs : List Formula) (goal : Formula) (h K : Nat) :
    Expr (width fs.length h K+(finalFrame fs h K).code.size) :=
  Expr.any ((List.finRange (h+1)).map fun j => frameAcceptance fs goal h K j.val)

theorem prefixExpression_value (fs : List Formula) (goal : Formula) (h K : Nat) (bits : Bits) :
    (prefixExpression fs goal h K).value (memory (width fs.length h K) (finalFrame fs h K).code bits) =
      prefixMarkedB fs goal h K (decode (fun i => bits i.val)) := by
  simp only [prefixExpression, Expr.value_any, List.any_map, Function.comp_def, prefixMarkedB]
  apply List.any_congr rfl
  intro j
  exact frameAcceptance_value fs goal h K j.val (Nat.le_of_lt_succ j.isLt) bits

/-- Appends the prefix acceptance expression to the final frame code and assembles the result with the expression output as its designated wire. -/
def prefixProgram (fs : List Formula) (goal : Formula) (h K : Nat) : Program (width fs.length h K) :=
  let frame := finalFrame fs h K
  let result := expression (width fs.length h K) (prefixExpression fs goal h K) frame.code
  ⟨assemble (width fs.length h K) result.2.toList, ⟨result.1, by
    simpa using (expression_correct (width fs.length h K) (prefixExpression fs goal h K)
      frame.code (Nat.le_refl _) (fun _ => false)).2.1⟩⟩

theorem prefixProgram_value (fs : List Formula) (goal : Formula) (h K : Nat) (bits : Bits) :
    (prefixProgram fs goal h K).value bits = prefixMarkedB fs goal h K (decode (fun i => bits i.val)) :=
  ((expression_correct (width fs.length h K) (prefixExpression fs goal h K)
    (finalFrame fs h K).code (Nat.le_refl _) bits).2.2).trans
      (prefixExpression_value fs goal h K bits)


end DLDS.ProofSearch.GridSearch
