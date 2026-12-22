import DLDS.Graph.DeductionGraph


open scoped Classical

namespace DLDS.Compression.SchedulerKeyEquality


/-- Deciding equality of two natural-number keys gives the Boolean comparison used for lookup. -/
@[simp]
theorem decide_eq_beq_nat (left right : Nat) :
    decide (left = right) = (left == right) := by
  by_cases equal : left = right
  · simp [equal]
  · simp [equal]

/-- Deciding equality of two formula labels gives the Boolean comparison used for lookup. -/
@[simp]
theorem decide_eq_beq_formula (left right : Formula) :
    decide (left = right) = (left == right) := by
  by_cases equal : left = right
  · simp [equal]
  · simp [equal]


end DLDS.Compression.SchedulerKeyEquality
