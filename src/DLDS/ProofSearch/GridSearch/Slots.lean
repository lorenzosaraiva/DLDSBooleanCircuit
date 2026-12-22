import DLDS.ProofSearch.GridSearch.Selection


open DLDS.Search.Circuit.Expr (choose)


 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic DLDS.Flow.Semantic.BranchingGrid DLDS.Search.Circuit

structure Slot (n : Nat) (α : Type) where
  live : α
  formula : Fin n → α
  dependency : Fin n → α

def Slot.map {n : Nat} {α β : Type} (f : α → β) (s : Slot n α) : Slot n β :=
  ⟨f s.live, fun i => f (s.formula i), fun i => f (s.dependency i)⟩

def project {n K : Nat} : Option (BranchToken n K) → Slot n Bool
  | none => ⟨false, fun _ => false, fun _ => false⟩
  | some t => ⟨true, fun i => decide (t.formulaColumn = i), fun i => t.dependency.get i⟩

def absent {n scope : Nat} : Slot n (Expr scope) :=
  ⟨.constant false, fun _ => .constant false, fun _ => .constant false⟩

def selectSlot {n K scope : Nat} (keys : Fin K → Expr scope)
    (slots : Fin K → Slot n (Expr scope)) : Slot n (Expr scope) :=
  ⟨lookup keys (fun k => (slots k).live),
   fun i => lookup keys (fun k => (slots k).formula i),
   fun i => lookup keys (fun k => (slots k).dependency i)⟩

def chooseSlot {n scope : Nat} (test : Expr scope) (yes no : Slot n (Expr scope)) :
    Slot n (Expr scope) :=
  ⟨choose test yes.live no.live, fun i => choose test (yes.formula i) (no.formula i),
   fun i => choose test (yes.dependency i) (no.dependency i)⟩

def denotes {n scope : Nat} (state : Bits) (slot : Slot n (Expr scope)) : Slot n Bool :=
  slot.map (fun e => e.value state)

@[simp] theorem denotes_absent {n scope : Nat} (bits : Bits) :
    denotes bits (absent : Slot n (Expr scope)) = ⟨false, fun _ => false, fun _ => false⟩ := rfl

theorem denotes_choose {n scope : Nat} (test : Expr scope) (yes no : Slot n (Expr scope))
    (bits : Bits) :
    denotes bits (chooseSlot test yes no) =
      if test.value bits then denotes bits yes else denotes bits no := by
  cases h : test.value bits <;>
    simp [denotes, Slot.map, chooseSlot, choose_value, h]

theorem lookup_selected {scope count : Nat} (selector values : Fin count → Expr scope)
    (bits : Bits) (key : Fin count)
    (selects : ∀ i, (selector i).value bits = decide (key = i)) :
    (lookup selector values).value bits = (values key).value bits := by
  simpa using lookup_value selector values bits (some key) (by simpa only [Option.some.injEq] using selects)

theorem denotes_selected {n K scope : Nat} (keys : Fin K → Expr scope)
    (slots : Fin K → Slot n (Expr scope)) (bits : Bits) (key : Fin K)
    (selects : ∀ i, (keys i).value bits = decide (key = i)) :
    denotes bits (selectSlot keys slots) = denotes bits (slots key) := by
  simp only [denotes, Slot.map, selectSlot]
  congr 1
  · exact lookup_selected _ _ bits key selects
  · funext i; exact lookup_selected _ _ bits key selects
  · funext i; exact lookup_selected _ _ bits key selects

def relation {scope count : Nat} (a b c : Fin count → Expr scope)
    (productionList : Fin count → Fin count → Fin count → Bool) : Expr scope :=
  lookup a (fun i => lookup b (fun j => lookup c (fun k => .constant (productionList i j k))))

theorem relation_value {scope count : Nat} (a b c : Fin count → Expr scope)
    (productionList : Fin count → Fin count → Fin count → Bool) (bits : Bits)
    (i j k : Fin count)
    (ha : ∀ x, (a x).value bits = decide (i = x))
    (hb : ∀ x, (b x).value bits = decide (j = x))
    (hc : ∀ x, (c x).value bits = decide (k = x)) :
    (relation a b c productionList).value bits = productionList i j k := by
  rw [relation, lookup_selected _ _ bits i ha, lookup_selected _ _ bits j hb,
    lookup_selected _ _ bits k hc]
  rfl

structure SymbolicStep (n K scope : Nat) where
  slots : Fin K → Slot n (Expr scope)
  error : Expr scope

def stopStep {n K scope : Nat} (source : Fin K → Expr scope)
    (slots : Fin K → Slot n (Expr scope)) : SymbolicStep n K scope :=
  let selected := selectSlot source slots
  { slots := fun i => chooseSlot (.conj selected.live (source i)) absent (slots i)
    error := .neg selected.live }

/-- Moves a live source to the same slot or a vacant target and clears a distinct source slot. An invalid move sets the error expression. -/
def moveStep {n K scope : Nat} (source target : Fin K → Expr scope)
    (slots : Fin K → Slot n (Expr scope)) : SymbolicStep n K scope :=
  let selected := selectSlot source slots
  let vacant := .neg (selectSlot target slots).live
  let valid := .conj selected.live ((equivalent source target).disj vacant)
  { slots := fun i => chooseSlot (.conj valid (target i)) selected
      (chooseSlot (.conj valid (source i)) absent (slots i))
    error := .neg valid }

/-- Copies a live source into a distinct vacant target while keeping the source. An invalid fork sets the error expression. -/
def forkStep {n K scope : Nat} (source target : Fin K → Expr scope)
    (slots : Fin K → Slot n (Expr scope)) : SymbolicStep n K scope :=
  let selected := selectSlot source slots
  let vacant := .neg (selectSlot target slots).live
  let valid := .conj selected.live (.conj (.neg (equivalent source target)) vacant)
  { slots := fun i => chooseSlot (.conj valid (target i)) selected (slots i)
    error := .neg valid }

/-- Checks the live premise, implication shape and target availability, then writes the conclusion with the antecedent removed from the dependencies. A failed check sets the error expression. -/
def introStep {K scope : Nat} (fs : List Formula)
    (source target : Fin K → Expr scope) (antecedent conclusion : Fin fs.length → Expr scope)
    (slots : Fin K → Slot fs.length (Expr scope)) : SymbolicStep fs.length K scope :=
  let selected := selectSlot source slots
  let shape := relation conclusion antecedent selected.formula
    (fun c a p => decide (fs.get c = fs.get a >> fs.get p))
  let available := (equivalent source target).disj (.neg (selectSlot target slots).live)
  let valid := .conj selected.live (.conj shape available)
  let output : Slot fs.length (Expr scope) :=
    ⟨.constant true, conclusion, fun i => .conj (selected.dependency i)
      (.neg (lookup antecedent (fun a => .constant (decide (fs.get i = fs.get a)))))⟩
  { slots := fun i => chooseSlot (.conj valid (target i)) output
      (chooseSlot (.conj valid (source i)) absent (slots i))
    error := .neg valid }

/-- Checks distinct live premises, the implication shape and target availability. On success it writes the conclusion with the union of the premise dependencies and clears the consumed slots other than the target. -/
def elimStep {K scope : Nat} (fs : List Formula)
    (source minor target : Fin K → Expr scope) (conclusion : Fin fs.length → Expr scope)
    (slots : Fin K → Slot fs.length (Expr scope)) : SymbolicStep fs.length K scope :=
  let major := selectSlot source slots
  let small := selectSlot minor slots
  let shape := relation major.formula small.formula conclusion
    (fun m p c => decide (fs.get m = fs.get p >> fs.get c))
  let available := ((equivalent source target).disj (equivalent minor target)).disj
    (.neg (selectSlot target slots).live)
  let valid := .conj major.live (.conj small.live
    (.conj (.neg (equivalent source minor)) (.conj shape available)))
  let output : Slot fs.length (Expr scope) :=
    ⟨.constant true, conclusion, fun i => (major.dependency i).disj (small.dependency i)⟩
  { slots := fun i => chooseSlot (.conj valid (target i)) output
      (chooseSlot (.conj valid ((source i).disj (minor i))) absent (slots i))
    error := .neg valid }

def Represents {n K scope : Nat} (slots : Fin K → Slot n (Expr scope))
    (bits : Bits) (state : BranchState n K) : Prop :=
  ∀ i, denotes bits (slots i) = project (state i)

theorem project_age {n K : Nat} (level : Nat) (state : BranchState n K) (i : Fin K) :
    project (ageState level state i) = project (state i) := by
  cases h : state i <;> simp [ageState, h, ageToken, project]

theorem Represents.age {n K scope : Nat} {slots : Fin K → Slot n (Expr scope)}
    {bits : Bits} {state : BranchState n K} (h : Represents slots bits state) (level : Nat) :
    Represents slots bits (ageState level state) := by
  intro i; rw [project_age]; exact h i

theorem selected_live {n K scope : Nat} (keys : Fin K → Expr scope)
    (slots : Fin K → Slot n (Expr scope)) (bits : Bits) (state : BranchState n K)
    (h : Represents slots bits state) (key : Fin K)
    (selects : ∀ i, (keys i).value bits = decide (key = i)) :
    (selectSlot keys slots).live.value bits = (state key).isSome := by
  have eq := congrArg Slot.live ((denotes_selected keys slots bits key selects).trans (h key))
  simpa only [denotes, Slot.map] using eq.trans (by cases state key <;> rfl)

theorem equivalent_selected {K scope : Nat} (a b : Fin K → Expr scope)
    (bits : Bits) (i j : Fin K)
    (ha : ∀ k, (a k).value bits = decide (i = k))
    (hb : ∀ k, (b k).value bits = decide (j = k)) :
    (equivalent a b).value bits = decide (i = j) := by
  simpa only [Option.isSome_some, Bool.true_and, Option.some.injEq] using
    equivalent_value a b bits (some i) (some j) (by simpa only [Option.some.injEq] using ha)
      (by simpa only [Option.some.injEq] using hb)

end DLDS.ProofSearch.GridSearch
