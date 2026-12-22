import DLDS.Search.ReadingTemplate

namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared DLDS.Search.Circuit.Permitted
open DLDS.Search.SelectorRegister

/-- Assemble the complete tree in postorder while addressing its external inputs in preorder. -/
def assembleTemplate {b : Nat} (n w : Nat) (tmpl : Fin b → Expr ((2+2*w)+(b+b)))
    (input : Nat → Option Nat) : Nat → Nat → Store → (Fin b → Option Nat) × Store
  | 0,_,code => (fun _ => none,code)
  | h+1,off,code =>
    let start := off+(2+2*w)
    let l := assembleTemplate n w tmpl input h start code
    let r := assembleTemplate n w tmpl input h (start+registerWidth h w) l.2
    let out := templateWriter tmpl n r.2 (fun j => input (off+j)) l.1 r.1
    (fun j => some (out.1 j),out.2)

/-- All connected cell outputs lie in the extended store and compute the local transition exactly. -/
theorem assembledTemplate_correct {F I} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (n w h off) (input) (hi : ∀ i, InScope n (input i))
    (code : Store) (state : DLDS.Search.Circuit.Bits) :
    let out := assembleTemplate n w (cellTemplate (I:=I) basis d productionList w) input h off code
    Extends code out.2 ∧ (∀ j, InScope (n+out.2.size) (out.1 j)) ∧
    ∀ j, linkValue (memory n out.2 state) (out.1 j) =
      cellValues w (cellTransition (I:=I) basis d productionList w) (fun i => linkValue state (input i)) h off j := by
  induction h generalizing off code with
  | zero => exact ⟨Extends.refl _,by simp [assembleTemplate,InScope],fun _ => rfl⟩
  | succ h ih =>
    let start := off+(2+2*w)
    let l := assembleTemplate n w (cellTemplate (I:=I) basis d productionList w) input h start code
    let r := assembleTemplate n w (cellTemplate (I:=I) basis d productionList w) input h (start+registerWidth h w) l.2
    obtain ⟨le,lb,lv⟩ := ih start code
    obtain ⟨re,rb,rv⟩ := ih (start+registerWidth h w) l.2
    have le' : Extends code l.2 := le
    have re' : Extends l.2 r.2 := re
    have lb' : ∀ i, InScope (n+l.2.size) (l.1 i) := lb
    have result := templateWriter_correct (I:=I) basis d productionList n r.2 (fun j => input (off+j)) l.1 r.1 state
      (fun j => inScope_mono (hi _) (by omega))
      (fun j => inScope_mono (lb' j) (Nat.add_le_add_left re'.size_le n)) rb
    refine ⟨(le'.trans re').trans result.1,?_,?_⟩
    · intro j i eq
      change some _ = some i at eq
      cases eq
      exact result.2.1 j
    · intro j
      let final := templateWriter (cellTemplate (I:=I) basis d productionList w) n r.2 (fun j => input (off+j)) l.1 r.1
      change memory n final.2 state (final.1 j) = _
      rw [result.2.2 j]
      have hx (i : Nat) : linkValue (memory n r.2 state) (input i) = linkValue state (input i) := by
        cases e : input i with
        | none => rfl
        | some v => exact (assemble n r.2.toList).preserves_before _ _ (hi i v (by simp [e]))
      have hl (i) := (link_stable re' n state (lb' i)).trans (lv i)
      have hr (i) : linkValue (memory n r.2 state) (r.1 i) = _ := rv i
      simp only [hx,hl,hr]
      rfl

/-- Allocations grow by at most one local budget per nonempty cell. -/
theorem assembleTemplate_size {b} (n w h off) (tmpl) (input) (code : Store) :
    (assembleTemplate (b := b) n w tmpl input h off code).2.size ≤ code.size + (2^h-1)*(templateBudget tmpl-1) := by
  induction h generalizing off code with
  | zero => simp [assembleTemplate]
  | succ h ih =>
    let start := off+(2+2*w)
    let l := assembleTemplate n w tmpl input h start code
    let r := assembleTemplate n w tmpl input h (start+registerWidth h w) l.2
    have x : l.2.size ≤ _ := ih start code
    have y : r.2.size ≤ _ := ih (start+registerWidth h w) l.2
    have z := templateWriter_size tmpl n r.2 (fun j => input (off+j)) l.1 r.1
    change (templateWriter tmpl n r.2 (fun j => input (off+j)) l.1 r.1).2.size ≤ _
    have pos := Nat.two_pow_pos h
    rw [show 2^(h+1)-1 = (2^h-1)+(2^h-1)+1 by rw [pow_succ]; omega,Nat.add_mul,Nat.add_mul,one_mul]
    omega

/-- The selector failure component materializes the route and vertex fields of each reached or unused cell before its parent. -/
def structuredComponent {n F I : Nat} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (h w : Nat)
    (wires : Fin (registerWidth h w) → Fin n) : Component n where
  build code :=
    let out := assembleTemplate n w (cellTemplate (I := I) basis d productionList w) (inputLink wires) h 0 code
    expression n (linkExpr (n+out.2.size) (out.1 0)) out.2
  safe code := by
    let tmpl := cellTemplate (I := I) basis d productionList w
    let out := assembleTemplate n w tmpl (inputLink wires) h 0 code
    have ok := assembledTemplate_correct (I:=I) basis d productionList n w h 0 _ (inputLink_scope wires) code (fun _ => false)
    have e := expression_correct n (linkExpr (n+out.2.size) (out.1 0)) out.2 le_rfl (fun _ => false)
    exact ⟨ok.1.trans e.1,e.2.1⟩

/-- Every wire assignment yields exactly its marked-register bit, including failed decodes and failed runs. -/
theorem reading_component_correct_with {n F I} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList)
    (h w : Nat) (wires : Fin (registerWidth h w) → Fin n)
    (capacity : ([]::graphWords d).length ≤ 2^I) (support : ∀ v p, (v,p) ∈ productionList → ∃ a, basis a = v.FORMULA)
    (state : DLDS.Search.Circuit.Bits) :
    (structuredComponent (I := I) basis d productionList h w wires).Correct state
      (markedRegister productionList d h w (fun i => linkValue state (inputLink wires i))) := by
  intro code
  let tmpl := cellTemplate (I := I) basis d productionList w
  let out := assembleTemplate n w tmpl (inputLink wires) h 0 code
  let input := fun i => linkValue state (inputLink wires i)
  have ok := assembledTemplate_correct (I:=I) basis d productionList n w h 0 _ (inputLink_scope wires) code state
  have e := expression_correct n (linkExpr (n+out.2.size) (out.1 0)) out.2 le_rfl state
  refine e.2.2.trans ((linkExpr_value (ok.2.1 0) _).trans ((ok.2.2 0).trans ?_))
  have mark := (cellValues_represents basis d productionList h w 0 input capacity support).2.2
  rw [show dropBits 0 input = input by funext i; simp [dropBits]] at mark
  change cellValues w (cellTransition (I:=I) basis d productionList w) input h 0 0 = markedRegister productionList d h w input
  rw [mark,rootFailure_test]
  cases e : decodeRegister h w input <;> simp [markedRegister,e]

/-- Circuit-specific instruction allowance for the structured template and the final live link. -/
def structuredBudget {F I} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (w : Nat) :=
  templateBudget (cellTemplate (I:=I) basis d productionList w)

/-- Cell-proportional size for positive height, with one constant instruction for an empty register. -/
theorem structured_size_with_empty {n F I} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList)
    (h w) (wires : Fin (registerWidth h w) → Fin n) :
    (structuredComponent (I := I) basis d productionList h w wires).program.code.length ≤
      (2^h-1)*structuredBudget (I:=I) basis d productionList w + (if h=0 then 1 else 0) := by
  let tmpl := cellTemplate (I := I) basis d productionList w
  let out := assembleTemplate n w tmpl (inputLink wires) h 0 #[]
  have bound := assembleTemplate_size n w h 0 tmpl (inputLink wires) #[]
  simp only [Component.program,structuredComponent,assemble_length,Array.length_toList,expression_work]
  have small := linkExpr_work (n+out.2.size) (out.1 0)
  change out.2.size + work (linkExpr (n+out.2.size) (out.1 0)) ≤ _
  change out.2.size ≤ 0 + _ at bound
  change out.2.size ≤ 0 + (2^h-1)*(templateBudget tmpl-1) at bound
  have positive : 0 < templateBudget tmpl := Nat.zero_lt_succ _
  have decomp : structuredBudget (I:=I) basis d productionList w = (templateBudget tmpl-1)+1 := by change _ = _; unfold structuredBudget; change templateBudget tmpl = _; omega
  rw [decomp,Nat.mul_add,Nat.mul_one]
  by_cases zero : h=0
  · rw [if_pos zero]; have cells : 2^h-1=0 := by simp [zero];
    rw [cells] at bound ⊢; omega
  · have pos : 1 < 2^h := Nat.one_lt_pow (by omega) (by decide)
    rw [if_neg zero]; omega

end DLDS.Search.ReadingOracle
