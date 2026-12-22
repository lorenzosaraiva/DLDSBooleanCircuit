import DLDS.Search.StructuredReadingCell

 

namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared DLDS.Search.Circuit.Permitted

private def foldedAnd {n} : Expr n → Expr n → Expr n
  | .constant false,_ | _,.constant false => .constant false
  | .constant true,x | x,.constant true => x
  | x,y => .conj x y

private def foldedNot {n} : Expr n → Expr n
  | .constant b => .constant (!b)
  | e => e.neg

private def wireExpr {k n} (xs : Fin k → Expr n) : Expr k → Expr n
  | .bit i => xs i
  | .constant b => .constant b
  | .neg e => foldedNot (wireExpr xs e)
  | .conj a b => foldedAnd (wireExpr xs a) (wireExpr xs b)

private theorem substituted_value {k n} (xs : Fin k → Expr n) (s : DLDS.Search.Circuit.Bits)
    (bits : DLDS.Search.Circuit.Bits) (eq : ∀ i : Fin k, bits i=(xs i).value s) (e : Expr k) :
    (wireExpr xs e).value s = e.value bits := by
  induction e with
  | bit => exact (eq _).symm
  | constant => rfl
  | neg e ih =>
    rw [wireExpr,Expr.value,← ih]; generalize wireExpr xs e = a
    cases a <;> rfl
  | conj a b ha hb =>
    rw [wireExpr,Expr.value,← ha,← hb]
    generalize wireExpr xs a = l; generalize wireExpr xs b = r
    cases l <;> cases r <;> (try casesm* Bool) <;> simp [foldedAnd,Expr.value]

private theorem substituted_work {k n} (xs : Fin k → Expr n) (small : ∀ i, work (xs i) ≤ 1) (e : Expr k) :
    work (wireExpr xs e) ≤ 2*work e+1 := by
  have neg {d} (x : Expr d) : work (foldedNot x) ≤ work x+1 := by cases x <;> simp [foldedNot,work]
  have both {d} (x y : Expr d) : work (foldedAnd x y) ≤ work x+work y+1 := by
    cases x <;> cases y <;> (try casesm* Bool) <;> simp [foldedAnd,work] <;> omega
  induction e with
  | bit i => exact small i
  | constant b => simp [wireExpr,work]
  | neg e ih => exact (neg _).trans (by simp only [work]; omega)
  | conj a b ha hb => exact (both _ _).trans (by simp only [work]; omega)

/-- Formal input wires for one cell in header, left child, right child order. -/
def cellTemplate {F I} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (w : Nat) :=
  let a := 2+2*w
  let b := resultWidth F I w
  structuredCell basis d productionList w (fun i => .bit (i.castAdd (b+b)))
    (fun i => .bit ((i.castAdd b).natAdd a)) (fun i => .bit ((i.natAdd b).natAdd a))

/-- Materialize an expression template using references or false at absent child links. -/
def templateWriter {a b} (tmpl : Fin b → Expr (a+(b+b))) (n : Nat) (code : Store)
    (x : Fin a → Option Nat) (l r : Fin b → Option Nat) :=
  vector n b (fun j => wireExpr (fun i => linkExpr (n+code.size) (bundle x l r i)) (tmpl j)) code

/-- Work allowance for the expression template, including constant padding and the final mark link. -/
def templateBudget {a b} (tmpl : Fin b → Expr (a+(b+b))) :=
  (∑ j, (2*work (tmpl j)+1)) + 1

theorem templateWriter_size {a b} (tmpl : Fin b → Expr (a+(b+b))) (n : Nat) (code : Store)
    (x : Fin a → Option Nat) (l r : Fin b → Option Nat) :
    (templateWriter tmpl n code x l r).2.size ≤ code.size + (templateBudget tmpl - 1) := by
  simp only [templateWriter,vector_work,templateBudget,Nat.add_sub_cancel]
  exact Nat.add_le_add_left (Finset.sum_le_sum fun i _ => substituted_work _ (fun _ => linkExpr_work ..) _) _

theorem templateWriter_correct {F I w} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList)
    (n : Nat) (code : Store) (x : Fin (2+2*w) → Option Nat) (l r : Fin (resultWidth F I w) → Option Nat)
    (s : DLDS.Search.Circuit.Bits) (hx : ∀ i, InScope (n+code.size) (x i))
    (hl : ∀ i, InScope (n+code.size) (l i)) (hr : ∀ i, InScope (n+code.size) (r i)) :
    let out := templateWriter (cellTemplate (I:=I) basis d productionList w) n code x l r
    Extends code out.2 ∧ (∀ i, out.1 i < n+out.2.size) ∧ ∀ i, memory n out.2 s (out.1 i) =
      cellTransition basis d productionList w (fun j => linkValue (memory n code s) (x j))
        (fun j => linkValue (memory n code s) (l j)) (fun j => linkValue (memory n code s) (r j)) i := by
  let a := 2+2*w
  let b := resultWidth F I w
  let ins := bundle x l r
  let bits : DLDS.Search.Circuit.Bits := fun i => if h : i < a+(b+b) then linkValue (memory n code s) (ins ⟨i,h⟩) else false
  have scope (j) : InScope (n+code.size) (ins j) := by
    refine Fin.addCases (fun t => ?_) (fun k => Fin.addCases (fun t => ?_) (fun t => ?_) k) j <;>
      simp only [ins,bundle,Fin.addCases_left,Fin.addCases_right] <;> first | apply hx | apply hl | apply hr
  have ok := vector_correct n b (fun j => wireExpr (fun i => linkExpr (n+code.size) (ins i)) (cellTemplate basis d productionList w j)) code le_rfl s
  refine ⟨ok.1,ok.2.1,fun j => (ok.2.2 j).trans ?_⟩
  rw [substituted_value _ _ bits (fun i => by rw [show bits i = linkValue (memory n code s) (ins i) from dif_pos (show i.val < a+(b+b) from i.isLt)]; exact (linkExpr_value (scope i) _).symm)]
  unfold cellTemplate; rw [structuredCell_value]
  simp only [Expr.value]
  have read (i : Fin (a+(b+b))) : bits i = linkValue (memory n code s) (ins i) := dif_pos i.isLt
  simp only [read,ins,bundle,Fin.addCases_left,Fin.addCases_right]
end DLDS.Search.ReadingOracle
