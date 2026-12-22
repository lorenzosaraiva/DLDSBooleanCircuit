import DLDS.Compression.Driver.IndexedScheduler
import DLDS.ProofSearch.GridSearch.Acceptance
import DLDS.ProofSearch.GridSearch.Slots

 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic DLDS.Flow.Semantic.BranchingGrid DLDS.Search.Circuit DLDS.Flow.GridCertificateSoundness

def acceptanceExpression {scope : Nat} (fs : List Formula) (goal : Formula)
    (slot : Slot fs.length (Expr scope)) : Expr scope :=
  .conj slot.live (.conj
    (lookup slot.formula (fun i => .constant (decide (fs.get i = goal))))
    (Expr.all ((List.finRange fs.length).map fun i => .neg (slot.dependency i))))

theorem acceptanceExpression_value {scope K : Nat} (fs : List Formula) (goal : Formula)
    (slot : Slot fs.length (Expr scope)) (bits : Bits)
    (token : Option (BranchToken fs.length K)) (represented : denotes bits slot = project token) :
    (acceptanceExpression fs goal slot).value bits = compactAccepts fs goal token := by
  cases token with
  | none =>
    have live : slot.live.value bits = false := congrArg Slot.live represented
    simp [acceptanceExpression, Expr.value, live, compactAccepts]
  | some token =>
    have live : slot.live.value bits = true := congrArg Slot.live represented
    have col (i : Fin fs.length) : (slot.formula i).value bits = decide (token.formulaColumn = i) :=
      congrArg (fun s => s.formula i) represented
    have dep (i : Fin fs.length) : (slot.dependency i).value bits = token.dependency.get i :=
      congrArg (fun s => s.dependency i) represented
    have vec : token.dependency.toList = List.ofFn token.dependency.get := by
      simpa only [List.Vector.toList_ofFn] using congrArg List.Vector.toList (List.Vector.ofFn_get token.dependency).symm
    simp only [acceptanceExpression, Expr.value, live, Bool.true_and,
      lookup_selected _ _ bits token.formulaColumn col, Expr.value_all, List.all_map,
      Function.comp_def, compactAccepts, vec, List.ofFn_eq_map]
    simp only [Expr.value, dep, List.all_map, Function.comp_def]
    congr 1
    · simp [beq_iff_eq]


def inputBits {n h K : Nat} (register : Register n h K) : Bits :=
  fun i => if hi : i < width n h K then register ⟨i, hi⟩ else false

@[simp] theorem inputBits_inside {n h K : Nat} (register : Register n h K)
    (i : Fin (width n h K)) : inputBits register i.val = register i := by
  simp [inputBits, i.isLt]


end DLDS.ProofSearch.GridSearch
