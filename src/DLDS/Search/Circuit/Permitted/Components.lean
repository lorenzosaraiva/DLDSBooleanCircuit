import DLDS.Search.Circuit.Shared.Plan

 

namespace DLDS.Search.Circuit.Permitted
open Shared
set_option maxHeartbeats 4000000

/-- A shared straight-line builder. Its safety fields are proved at construction. -/
structure Component (n : Nat) where
  build : Store → Nat × Store
  safe : ∀ code, Extends code (build code).2 ∧ (build code).1 < n + (build code).2.size

def Component.Correct {n : Nat} (c : Component n) (state : Bits) (answer : Bool) : Prop :=
  ∀ code, memory n (c.build code).2 state (c.build code).1 = answer

/-- Compiles one Boolean expression as a component with a scoped output wire. -/
def Component.ofExpr {n : Nat} (e : Expr n) : Component n :=
  ⟨expression n e,fun code =>
    let h := expression_correct n e code (by omega) (fun _ => false)
    ⟨h.1,h.2.1⟩⟩

theorem Component.ofExpr_correct {n : Nat} (e : Expr n) (state : Bits) :
    (DLDS.Search.Circuit.Permitted.Component.ofExpr e).Correct state (e.value state) := by
  intro code
  change memory n (expression n e code).2 state (expression n e code).1 = _
  rw [(expression_correct n e code (by omega) state).2.2,memory_input_expression]

/-- Builds the two component codes in sequence and applies the supplied expression constructor to their output wires. -/
def Component.combine {n : Nat} (left right : Component n) (op : Bool → Bool → Bool)
    (term : ∀ {scope}, Expr scope → Expr scope → Expr scope)
    (termValue : ∀ {scope} (a b : Expr scope) state, (term a b).value state = op (a.value state) (b.value state)) :
    Component n where
  build code :=
    let l := left.build code
    let r := right.build l.2
    expression n (term (.bit ⟨l.1,by have h := (left.safe code).2; have h' := (right.safe l.2).1.size_le; dsimp [l,r] at *; omega⟩)
      (.bit ⟨r.1,(right.safe l.2).2⟩) : Expr (n+r.2.size)) r.2
  safe code := by
    let l := left.build code
    let r := right.build l.2
    have lb : l.1 < n+r.2.size := by
      have := (left.safe code).2
      have := (right.safe l.2).1.size_le
      dsimp [l,r] at *
      omega
    have h := expression_correct n
      (term (.bit ⟨l.1,lb⟩) (.bit ⟨r.1,(right.safe l.2).2⟩) : Expr (n+r.2.size))
      r.2 (by rfl) (fun _ => false)
    exact ⟨((left.safe code).1.trans (right.safe l.2).1).trans h.1,h.2.1⟩

theorem Component.combine_correct {n : Nat} (left right : Component n) (op term termValue)
    (state : Bits) (a b : Bool) (hl : left.Correct state a) (hr : right.Correct state b) :
    (left.combine right op term termValue).Correct state (op a b) := by
  intro code
  unfold combine
  rw [(expression_correct n _ _ (by rfl) state).2.2,termValue]
  simp only [Expr.value]
  rw [(right.safe (left.build code).2).1.stable n state _ (left.safe code).2,hl,hr]

def Component.or {n : Nat} (a b : Component n) : Component n :=
  a.combine b Bool.or (fun x y => Expr.disj x y) (fun _ _ _ => Expr.value_disj _ _ _)

def Component.and {n : Nat} (a b : Component n) : Component n :=
  a.combine b Bool.and (fun x y => Expr.conj x y) (fun _ _ _ => rfl)

theorem Component.and_false {n : Nat} (left right : Component n) (state : Bits)
    (hl : left.Correct state false) : (left.and right).Correct state false := by
  intro code
  unfold DLDS.Search.Circuit.Permitted.Component.and DLDS.Search.Circuit.Permitted.Component.combine
  rw [(expression_correct n _ _ (by rfl) state).2.2]
  simp only [Expr.value]
  rw [(right.safe (left.build code).2).1.stable n state _ (left.safe code).2,hl]
  rfl

/-- Builds the component and appends an expression negating its output wire. -/
def Component.not {n : Nat} (c : Component n) : Component n where
  build code :=
    let r := c.build code
    expression n (.neg (.bit ⟨r.1,(c.safe code).2⟩) : Expr (n+r.2.size)) r.2
  safe code := by
    have h := expression_correct n (.neg (.bit ⟨(c.build code).1,(c.safe code).2⟩) :
      Expr (n+(c.build code).2.size)) (c.build code).2 (by rfl) (fun _ => false)
    exact ⟨(c.safe code).1.trans h.1,h.2.1⟩

theorem Component.not_correct {n : Nat} (c : Component n) (state : Bits) (b : Bool)
    (hc : c.Correct state b) : c.not.Correct state (!b) := by
  intro code
  unfold DLDS.Search.Circuit.Permitted.Component.not
  rw [(expression_correct n _ _ (by rfl) state).2.2]
  simp only [Expr.value]
  rw [hc]

def Component.any {n : Nat} : List (Component n) → Component n
  | [] => .ofExpr (.constant false)
  | c :: cs => c.or (DLDS.Search.Circuit.Permitted.Component.any cs)

theorem Component.any_correct {n : Nat} (cs : List (Component n)) (bs : List Bool) (state : Bits)
    (correct : List.Forall₂ (fun c b => c.Correct state b) cs bs) :
    (DLDS.Search.Circuit.Permitted.Component.any cs).Correct state (bs.any id) := by
  induction correct with
  | nil => exact DLDS.Search.Circuit.Permitted.Component.ofExpr_correct (.constant false) state
  | cons head tail ih =>
    exact DLDS.Search.Circuit.Permitted.Component.combine_correct _ _ _ _ (fun _ _ _ => Expr.value_disj _ _ _) state _ _ head ih

/-- Builds the component from empty storage, assembles its instruction sequence and uses the returned output wire as the program output. -/
def Component.program {n : Nat} (c : Component n) : Program n :=
  ⟨assemble n (c.build #[]).2.toList,⟨(c.build #[]).1,by simpa using (c.safe #[]).2⟩⟩

theorem Component.program_correct {n : Nat} (c : Component n) (state : Bits) (answer : Bool)
    (hc : c.Correct state answer) : c.program.value state = answer := hc #[]

end DLDS.Search.Circuit.Permitted
