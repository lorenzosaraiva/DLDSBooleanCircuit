import DLDS.ProofSearch.GridSearch.Elimination


open DLDS.Search.Circuit.Expr (choose)


 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic DLDS.Flow.Semantic.BranchingGrid DLDS.Search.Circuit

def chooseStep {n K scope : Nat} (test : Expr scope)
    (yes no : SymbolicStep n K scope) : SymbolicStep n K scope :=
  ⟨fun i => chooseSlot test (yes.slots i) (no.slots i), choose test yes.error no.error⟩

theorem chooseStep_correct {n K scope : Nat} (test : Expr scope)
    (yes no : SymbolicStep n K scope) (bits : Bits) (result : StepResult n K)
    (h : if test.value bits then StepRepresents yes bits result else StepRepresents no bits result) :
    StepRepresents (chooseStep test yes no) bits result := by
  cases hv : test.value bits <;>
    simpa [StepRepresents, Represents, chooseStep, denotes_choose, choose_value, hv] using h

def idleStep {n K scope : Nat} (slots : Fin K → Slot n (Expr scope)) : SymbolicStep n K scope :=
  ⟨slots, .constant false⟩

structure Row (n K scope : Nat) where
  tag : Fin 6 → Expr scope
  source : Fin K → Expr scope
  minor : Fin K → Expr scope
  target : Fin K → Expr scope
  antecedent : Fin n → Expr scope
  conclusion : Fin n → Expr scope

def Row.value {n K scope : Nat} (row : Row n K scope) (bits : Bits) : Fields n K :=
  ⟨fun i => (row.tag i).value bits, fun i => (row.source i).value bits,
   fun i => (row.minor i).value bits, fun i => (row.target i).value bits,
   fun i => (row.antecedent i).value bits, fun i => (row.conclusion i).value bits⟩

def Row.first {n K scope : Nat} (row : Row n K scope) : Row n K scope :=
  ⟨firstFlag row.tag, firstFlag row.source, firstFlag row.minor, firstFlag row.target,
   firstFlag row.antecedent, firstFlag row.conclusion⟩

def Row.mode {n K scope : Nat} (row : Row n K scope) (tag : Fin 6) : Expr scope :=
  let active := firstFlag row.tag tag
  match tag.val with
  | 1 => .conj active (present row.source)
  | 2 | 3 => Expr.all [active, present row.source, present row.target]
  | 4 => Expr.all [active, present row.source, present row.target,
      present row.antecedent, present row.conclusion]
  | 5 => Expr.all [active, present row.source, present row.minor,
      present row.target, present row.conclusion]
  | _ => .constant false

/-- Uses the mode selectors to choose a stop, move, fork, introduction or elimination step. The remaining case leaves the slots idle. -/
def rowExpressions {K scope : Nat} (fs : List Formula) (row : Row fs.length K scope)
    (slots : Fin K → Slot fs.length (Expr scope)) : SymbolicStep fs.length K scope :=
  let first := row.first
  chooseStep (row.mode 1) (stopStep first.source slots) <|
  chooseStep (row.mode 2) (moveStep first.source first.target slots) <|
  chooseStep (row.mode 3) (forkStep first.source first.target slots) <|
  chooseStep (row.mode 4) (introStep fs first.source first.target first.antecedent first.conclusion slots) <|
  chooseStep (row.mode 5) (elimStep fs first.source first.minor first.target first.conclusion slots) <|
  idleStep slots

theorem row_correct {K scope d : Nat} (fs : List Formula) (level : Nat)
    (state : BranchState fs.length K) (slots : Fin K → Slot fs.length (Expr scope))
    (row : Row fs.length K scope) (bits : Bits)
    (valid : StateInvariant fs d state) (rep : Represents slots bits state) :
    StepRepresents (rowExpressions fs row slots) bits
      (executeInstruction fs level state (decodeFields (row.value bits))) := by
  have idle : StepRepresents (idleStep slots) bits (executeInstruction fs level state .idle) :=
    ⟨rep.age level, rfl⟩
  have selS := firstFlag_value row.source
  have selM := firstFlag_value row.minor
  have selT := firstFlag_value row.target
  have selA := firstFlag_value row.antecedent
  have selC := firstFlag_value row.conclusion
  unfold rowExpressions
  apply chooseStep_correct
  split
  · rename_i hm
    simp only [Row.mode, Expr.value, firstFlag_value, present_value,
      Bool.and_eq_true, decide_eq_true_eq] at hm
    obtain ⟨tag, source⟩ := hm
    obtain ⟨p, hp⟩ := Option.isSome_iff_exists.mp source
    have decoded : decodeFields (row.value bits) = .stop p := by
      simp [decodeFields, Row.value, tag, hp]
    rw [decoded]
    exact stop_correct fs level state slots _ bits p rep (by
      intro i; simpa only [Row.first, hp, Option.some.injEq] using selS i bits)
  · rename_i noStop
    apply chooseStep_correct
    split
    · rename_i hm
      simp only [Row.mode, Expr.value_all, List.all_cons, List.all_nil,
        Bool.and_true, firstFlag_value, present_value, Bool.and_eq_true,
        decide_eq_true_eq] at hm
      obtain ⟨tag, source, target⟩ := hm
      obtain ⟨p, hp⟩ := Option.isSome_iff_exists.mp source
      obtain ⟨r, hr⟩ := Option.isSome_iff_exists.mp target
      have decoded : decodeFields (row.value bits) = .move p r := by
        simp [decodeFields, Row.value, tag, hp, hr]
      rw [decoded]
      exact move_correct fs level state slots _ _ bits p r rep
        (by intro i; simpa only [Row.first, hp, Option.some.injEq] using selS i bits)
        (by intro i; simpa only [Row.first, hr, Option.some.injEq] using selT i bits)
    · rename_i noMove
      apply chooseStep_correct
      split
      · rename_i hm
        simp only [Row.mode, Expr.value_all, List.all_cons, List.all_nil,
          Bool.and_true, firstFlag_value, present_value, Bool.and_eq_true,
          decide_eq_true_eq] at hm
        obtain ⟨tag, source, target⟩ := hm
        obtain ⟨p, hp⟩ := Option.isSome_iff_exists.mp source
        obtain ⟨r, hr⟩ := Option.isSome_iff_exists.mp target
        have decoded : decodeFields (row.value bits) = .fork p r := by
          simp [decodeFields, Row.value, tag, hp, hr]
        rw [decoded]
        exact fork_correct fs level state slots _ _ bits p r rep
          (by intro i; simpa only [Row.first, hp, Option.some.injEq] using selS i bits)
          (by intro i; simpa only [Row.first, hr, Option.some.injEq] using selT i bits)
      · rename_i noFork
        apply chooseStep_correct
        split
        · rename_i hm
          simp only [Row.mode, Expr.value_all, List.all_cons, List.all_nil,
            Bool.and_true, firstFlag_value, present_value, Bool.and_eq_true,
            decide_eq_true_eq] at hm
          obtain ⟨tag, source, target, antecedent, conclusion⟩ := hm
          obtain ⟨p, hp⟩ := Option.isSome_iff_exists.mp source
          obtain ⟨r, hr⟩ := Option.isSome_iff_exists.mp target
          obtain ⟨a, ha⟩ := Option.isSome_iff_exists.mp antecedent
          obtain ⟨c, hc⟩ := Option.isSome_iff_exists.mp conclusion
          have decoded : decodeFields (row.value bits) = .intro p r a c := by
            simp [decodeFields, Row.value, tag, hp, hr, ha, hc]
          rw [decoded]
          exact intro_correct fs level state slots _ _ _ _ bits p r a c valid rep
            (by intro i; simpa only [Row.first, hp, Option.some.injEq] using selS i bits)
            (by intro i; simpa only [Row.first, hr, Option.some.injEq] using selT i bits)
            (by intro i; simpa only [Row.first, ha, Option.some.injEq] using selA i bits)
            (by intro i; simpa only [Row.first, hc, Option.some.injEq] using selC i bits)
        · rename_i noIntro
          apply chooseStep_correct
          split
          · rename_i hm
            simp only [Row.mode, Expr.value_all, List.all_cons, List.all_nil,
              Bool.and_true, firstFlag_value, present_value, Bool.and_eq_true,
              decide_eq_true_eq] at hm
            obtain ⟨tag, source, minor, target, conclusion⟩ := hm
            obtain ⟨p, hp⟩ := Option.isSome_iff_exists.mp source
            obtain ⟨m, hm⟩ := Option.isSome_iff_exists.mp minor
            obtain ⟨r, hr⟩ := Option.isSome_iff_exists.mp target
            obtain ⟨c, hc⟩ := Option.isSome_iff_exists.mp conclusion
            have decoded : decodeFields (row.value bits) = .elim p m r c := by
              simp [decodeFields, Row.value, tag, hp, hm, hr, hc]
            rw [decoded]
            exact elim_correct fs level state slots _ _ _ _ bits p m r c valid rep
              (by intro i; simpa only [Row.first, hp, Option.some.injEq] using selS i bits)
              (by intro i; simpa only [Row.first, hm, Option.some.injEq] using selM i bits)
              (by intro i; simpa only [Row.first, hr, Option.some.injEq] using selT i bits)
              (by intro i; simpa only [Row.first, hc, Option.some.injEq] using selC i bits)
          · rename_i noElim
            suffices decoded : decodeFields (row.value bits) = .idle by simpa [decoded] using idle
            simp only [Row.mode, Expr.value, Expr.value_all, List.all_cons, List.all_nil,
              Bool.and_true, firstFlag_value, present_value] at noStop noMove noFork noIntro noElim
            cases tag : firstSet (fun i => (row.tag i).value bits) with
            | none => simp [decodeFields, Row.value, tag]
            | some t =>
              fin_cases t <;> simp only [decodeFields, Row.value, tag, Option.map_some, Fin.val_zero,
                Fin.val_one, Fin.val_ofNat] <;>
                first | rfl | (split <;> simp_all)

end DLDS.ProofSearch.GridSearch
