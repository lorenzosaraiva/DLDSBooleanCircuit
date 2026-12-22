import DLDS.Search.Circuit.Shared.Program

 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared

def bindWire {n m : Nat} (inputs : Fin n → Fin m) (wire : Nat) : Nat :=
  if h : wire < n then (inputs ⟨wire,h⟩).val else m+(wire-n)

/-- Extends an input-wire map to an index in the input and work wires by applying the wire binding and its range proof. -/
def bindIndex {n m : Nat} (inputs : Fin n → Fin m) (k : Nat) :
    Fin (n+k) → Fin (m+k) := fun i =>
  ⟨bindWire inputs i.val, by
    unfold bindWire
    split
    · have := (inputs ⟨i.val,by assumption⟩).isLt; omega
    · have := i.isLt; omega⟩


@[simp] theorem bindWire_fresh {n m : Nat} (f : Fin n → Fin m) :
    bindWire f n = m := by simp [bindWire]

theorem bindWire_lift {n m : Nat} (f : Fin n → Fin m) (k i : Nat) :
    bindWire (bindIndex f k) i = bindWire f i := by
  by_cases small : i < n
  · have upper : i < n+k := by omega
    simp [bindWire,bindIndex,small,upper]
  · by_cases upper : i < n+k
    · simp [bindWire,bindIndex,small,upper]
    · simp [bindWire,bindIndex,small,upper]
      omega

def bindStep {n m : Nat} (f : Fin n → Fin m) : Step n → Step m
  | .constant b => .constant b
  | .copy a => .copy (f a)
  | .neg a => .neg (f a)
  | .conj a b => .conj (f a) (f b)

theorem bindStep_value {n m : Nat} (f : Fin n → Fin m) (step : Step n)
    (prior fresh : Bits) (agree : ∀ i : Fin n, fresh (f i).val = prior i.val) :
    (bindStep f step).value fresh = step.value prior := by
  cases step <;> simp [bindStep,Step.value,agree]


def bindSequence {n m : Nat} (f : Fin n → Fin m) : Sequence n → Sequence m
  | .nil _ => .nil m
  | .cons head tail => .cons (bindStep f head) (bindSequence (bindIndex f 1) tail)

@[simp] theorem bindSequence_length {n m : Nat} (f : Fin n → Fin m) (code : Sequence n) :
    (bindSequence f code).length = code.length := by
  induction code generalizing m with
  | nil => rfl
  | cons head tail ih => simp [bindSequence,Sequence.length,ih]


theorem bindSequence_run {n m : Nat} (f : Fin n → Fin m) (code : Sequence n)
    (prior fresh : Bits) (agree : ∀ i : Fin n, fresh (f i).val = prior i.val)
    (i : Nat) (inside : i < n+code.length) :
    (bindSequence f code).run fresh (bindWire f i) = code.run prior i := by
  induction code generalizing m prior fresh i with
  | @nil n =>
    have hi : i < n := by simpa [Sequence.length] using inside
    simpa [bindSequence,Sequence.run,bindWire,hi] using agree ⟨i,hi⟩
  | @cons n head tail ih =>
    simp only [Sequence.length] at inside
    have step := bindStep_value f head prior fresh agree
    have next : ∀ a : Fin (n+1),
        (Function.update fresh m ((bindStep f head).value fresh)) ((bindIndex f 1 a).val) =
        (Function.update prior n (head.value prior)) a.val := by
      intro a
      by_cases small : a.val < n
      · have bound := (f ⟨a.val,small⟩).isLt
        have ag := agree ⟨a.val,small⟩
        simp [bindIndex,bindWire,small,show a.val ≠ n by omega,
          show (f ⟨a.val,small⟩).val ≠ m by omega,ag]
      · have eq : a.val = n := by omega
        change Function.update fresh m ((bindStep f head).value fresh) (bindWire f a.val) = _
        rw [eq,bindWire_fresh,step]
        simp
    have result := ih (bindIndex f 1) _ _ next i (by omega)
    simpa only [bindSequence,Sequence.run,bindWire_lift] using result

def shiftSequence {n m : Nat} (eq : n = m) (code : Sequence n) : Sequence m :=
  eq ▸ code
@[simp] theorem shiftSequence_length {n m : Nat} (eq : n=m) (code : Sequence n) :
    (shiftSequence eq code).length = code.length := by subst m; rfl
@[simp] theorem shiftSequence_run {n m : Nat} (eq : n=m) (code : Sequence n) (state : Bits) :
    (shiftSequence eq code).run state = code.run state := by subst m; rfl

def appendSequence {n : Nat} (first : Sequence n) :
    Sequence (n+first.length) → Sequence n :=
  match first with
  | .nil _ => fun last => shiftSequence (by simp [Sequence.length]) last
  | .cons head tail => fun last => .cons head (appendSequence tail
      (shiftSequence (by simp [Sequence.length]; omega) last))

@[simp] theorem appendSequence_length {n : Nat} (first : Sequence n)
    (last : Sequence (n+first.length)) :
    (appendSequence first last).length = first.length+last.length := by
  induction first with
  | nil => simp [appendSequence,Sequence.length]
  | cons head tail ih => simp [appendSequence,Sequence.length,ih]; omega

theorem appendSequence_run {n : Nat} (first : Sequence n)
    (last : Sequence (n+first.length)) (state : Bits) :
    (appendSequence first last).run state = last.run (first.run state) := by
  induction first generalizing state with
  | nil => simp [appendSequence,Sequence.run]
  | cons head tail ih => simp [appendSequence,Sequence.run,ih]


/-- Appends the bound program to the supplied instruction sequence and transports its output wire through the input-wire map. -/
def bindProgram {n m : Nat} (front : Sequence m) (f : Fin n → Fin (m+front.length))
    (program : Program n) : Program m where
  code := appendSequence front (bindSequence f program.code)
  output := ⟨bindWire f program.output.val,by
    have bound := (bindIndex f program.code.length program.output).isLt
    simpa only [appendSequence_length,bindSequence_length,Nat.add_assoc] using bound⟩

theorem bindProgram_value {n m : Nat} (front : Sequence m) (f : Fin n → Fin (m+front.length))
    (program : Program n) (prior fresh : Bits)
    (agree : ∀ i : Fin n, front.run fresh (f i).val = prior i.val) :
    (bindProgram front f program).value fresh = program.value prior := by
  unfold bindProgram Program.value
  rw [appendSequence_run]
  exact bindSequence_run f program.code prior (front.run fresh) agree _ program.output.isLt

theorem bindProgram_steps {n m : Nat} (front : Sequence m) (f : Fin n → Fin (m+front.length))
    (program : Program n) :
    (bindProgram front f program).code.length = front.length+program.code.length := by
  simp [bindProgram]

end DLDS.ProofSearch.GridSearch
