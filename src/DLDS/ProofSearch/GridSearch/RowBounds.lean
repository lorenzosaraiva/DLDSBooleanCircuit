import DLDS.ProofSearch.GridSearch.Assembly
import DLDS.ProofSearch.GridSearch.Marking
import DLDS.ProofSearch.GridSearch.OperationBounds


open DLDS.Search.Circuit.Expr (choose)


 

section
namespace DLDS.ProofSearch.GridSearch
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared

def Row.Unit {n K scope : Nat} (row : Row n K scope) : Prop :=
  (∀ i, (row.tag i).size ≤ 1) ∧ (∀ i, (row.source i).size ≤ 1) ∧
  (∀ i, (row.minor i).size ≤ 1) ∧ (∀ i, (row.target i).size ≤ 1) ∧
  (∀ i, (row.antecedent i).size ≤ 1) ∧ (∀ i, (row.conclusion i).size ≤ 1)

theorem first_small {scope count n K : Nat} (fields : Fin count → Expr scope)
    (key : Fin count) (small : ∀ i, (fields i).size ≤ 1) (countBound : count ≤ 6+n+K) :
    (firstFlag fields key).size ≤ _root_.DLDS.selectorFieldBound n K := by
  have bound := size_firstFlag fields key 1 small
  unfold _root_.DLDS.selectorFieldBound
  omega

theorem mode_small {n K scope : Nat} (row : Row n K scope) (unit : row.Unit) (tag : Fin 6) :
    (row.mode tag).size ≤ modeBound n K := by
  have active := first_small row.tag tag unit.1 (by omega : 6 ≤ 6+n+K)
  let P := 1+5*(6+n+K)
  have ps : (present row.source).size ≤ P := by have := size_present row.source 1 unit.2.1; dsimp [P]; omega
  have pm : (present row.minor).size ≤ P := by have := size_present row.minor 1 unit.2.2.1; dsimp [P]; omega
  have pt : (present row.target).size ≤ P := by have := size_present row.target 1 unit.2.2.2.1; dsimp [P]; omega
  have pa : (present row.antecedent).size ≤ P := by have := size_present row.antecedent 1 unit.2.2.2.2.1; dsimp [P]; omega
  have pc : (present row.conclusion).size ≤ P := by have := size_present row.conclusion 1 unit.2.2.2.2.2; dsimp [P]; omega
  have listBound (xs : List (Expr scope)) (len : xs.length ≤ 5)
      (hb : ∀ e ∈ xs, e.size ≤ _root_.DLDS.selectorFieldBound n K+P) : (Expr.all xs).size ≤ modeBound n K := by
    have b := size_all xs (_root_.DLDS.selectorFieldBound n K+P) hb
    have prod := Nat.mul_le_mul_right (1+(_root_.DLDS.selectorFieldBound n K+P)) len
    unfold modeBound
    dsimp [P] at *
    omega
  have flag (t : Fin 6) : (firstFlag row.tag t).size ≤ _root_.DLDS.selectorFieldBound n K+P :=
    (first_small row.tag t unit.1 (by omega)).trans (Nat.le_add_right _ _)
  fin_cases tag
  · simp [Row.mode, Expr.size, modeBound]
  · change 1+(firstFlag row.tag 1).size+(present row.source).size ≤ _
    have a := first_small row.tag (1 : Fin 6) unit.1 (by omega : 6 ≤ 6+n+K)
    unfold modeBound
    dsimp [P] at *
    omega
  · apply listBound _ (by simp)
    intro e he; simp only [List.mem_cons, List.not_mem_nil, or_false] at he
    rcases he with rfl | rfl | rfl
    · exact flag _
    · omega
    · omega
  · apply listBound _ (by simp)
    intro e he; simp only [List.mem_cons, List.not_mem_nil, or_false] at he
    rcases he with rfl | rfl | rfl
    · exact flag _
    · omega
    · omega
  · apply listBound _ (by simp)
    intro e he; simp only [List.mem_cons, List.not_mem_nil, or_false] at he
    rcases he with rfl | rfl | rfl | rfl | rfl
    · exact flag _
    · omega
    · omega
    · omega
    · omega
  · apply listBound _ (by simp)
    intro e he; simp only [List.mem_cons, List.not_mem_nil, or_false] at he
    rcases he with rfl | rfl | rfl | rfl | rfl
    · exact flag _
    · omega
    · omega
    · omega
    · omega

theorem SymbolicStep.SizeBound.mono {n K scope A B : Nat} {step : SymbolicStep n K scope}
    (h : step.SizeBound A) (le : A ≤ B) : step.SizeBound B :=
  ⟨fun i => (h.1 i).mono le, h.2.trans le⟩

theorem chooseStep_size {n K scope : Nat} (test : Expr scope) (yes no : SymbolicStep n K scope)
    (T A B : Nat) (ht : test.size ≤ T) (hy : yes.SizeBound A) (hn : no.SizeBound B) :
    (chooseStep test yes no).SizeBound (7+2*T+A+B) :=
  ⟨fun i => size_chooseSlot test _ _ T A B ht (hy.1 i) (hn.1 i),
   by change (choose test yes.error no.error).size ≤ _; rw [size_choose]; have := hy.2; have := hn.2; omega⟩

theorem row_size {K scope : Nat} (fs : List Formula) (row : Row fs.length K scope)
    (slots : Fin K → Slot fs.length (Expr scope)) (unit : row.Unit)
    (small : ∀ i, (slots i).SizeBound 1) :
    (rowExpressions fs row slots).SizeBound (rowBound fs.length K-5) := by
  have s : ∀ i, (row.first.source i).size ≤ _root_.DLDS.selectorFieldBound fs.length K :=
    fun i => first_small row.source i unit.2.1 (by omega)
  have m : ∀ i, (row.first.minor i).size ≤ _root_.DLDS.selectorFieldBound fs.length K :=
    fun i => first_small row.minor i unit.2.2.1 (by omega)
  have t : ∀ i, (row.first.target i).size ≤ _root_.DLDS.selectorFieldBound fs.length K :=
    fun i => first_small row.target i unit.2.2.2.1 (by omega)
  have a : ∀ i, (row.first.antecedent i).size ≤ _root_.DLDS.selectorFieldBound fs.length K :=
    fun i => first_small row.antecedent i unit.2.2.2.2.1 (by omega)
  have c : ∀ i, (row.first.conclusion i).size ≤ _root_.DLDS.selectorFieldBound fs.length K :=
    fun i => first_small row.conclusion i unit.2.2.2.2.2 (by omega)
  have ops := operation_sizes fs rfl row.first.source row.first.minor row.first.target
    row.first.antecedent row.first.conclusion slots s m t a c small
  have idle : (idleStep slots).SizeBound 1 := ⟨small, Nat.le_refl _⟩
  have last := chooseStep_size (row.mode 5) _ _ _ _ _ (mode_small row unit 5) ops.2.2.2.2 idle
  have fourth := chooseStep_size (row.mode 4) _ _ _ _ _ (mode_small row unit 4) ops.2.2.2.1 last
  have third := chooseStep_size (row.mode 3) _ _ _ _ _ (mode_small row unit 3) ops.2.2.1 fourth
  have second := chooseStep_size (row.mode 2) _ _ _ _ _ (mode_small row unit 2) ops.2.1 third
  have first := chooseStep_size (row.mode 1) _ _ _ _ _ (mode_small row unit 1) ops.1 second
  apply first.mono
  unfold rowBound
  omega

theorem stateFields_size {n K scope : Nat} (slots : Fin K → Slot n (Expr scope))
    (error : Expr scope) (B : Nat)
    (small : ∀ i, (slots i).SizeBound B) (he : error.size ≤ B) (i : Fin (stateWidth n K)) :
    (stateFields slots error i).size ≤ B := by
  refine Fin.cases he (fun j => ?_) i
  dsimp only [stateFields, Fin.cases_succ]
  generalize finProdFinEquiv.symm j = pair
  rcases pair with ⟨k,f⟩
  refine Fin.cases (small k).1 (fun a => ?_) f
  refine Fin.addCases (fun x => ?_) (fun x => ?_) a
  · simpa only [slotFields, Fin.cases_succ, Fin.addCases_left] using (small k).2.1 x
  · simpa only [slotFields, Fin.cases_succ, Fin.addCases_right] using (small k).2.2 x

theorem vector_steps {scope : Nat} (base count : Nat) (fields : Fin count → Expr scope)
    (code : Store) (B : Nat) (hb : ∀ i, (fields i).size ≤ B) :
    (vector base count fields code).2.size ≤ code.size+count*B := by
  induction count generalizing code with
  | zero => simp [vector]
  | succ count ih =>
    have head := expression_steps base (fields 0) code
    have tail := ih (fun i => fields i.succ) (expression base (fields 0) code).2 (fun i => hb i.succ)
    have first := hb 0
    simp only [vector]
    nlinarith

theorem inputRow_unit (n h K : Nat) (row : Fin h) (code : Store) :
    (inputRow n h K row code).Unit :=
  ⟨fun _ => Nat.le_refl _, fun _ => Nat.le_refl _, fun _ => Nat.le_refl _,
    fun _ => Nat.le_refl _, fun _ => Nat.le_refl _, fun _ => Nat.le_refl _⟩

theorem frame_slots_small {n K base : Nat} (frame : Frame n K base) (i : Fin K) :
    (symbolicState (frameFields frame) i).SizeBound 1 :=
  ⟨Nat.le_refl _, fun _ => Nat.le_refl _, fun _ => Nat.le_refl _⟩

theorem advance_steps (fs : List Formula) (h K : Nat) (row : Fin h)
    (frame : Frame fs.length K (width fs.length h K)) :
    (advance fs h K row frame).code.size ≤ frame.code.size + stateWidth fs.length K*rowBound fs.length K := by
  apply vector_steps
  intro i
  have bound := row_size fs (inputRow fs.length h K row frame.code)
    (symbolicState (frameFields frame)) (inputRow_unit _ _ _ _ _) (frame_slots_small frame)
  apply stateFields_size _ _ (rowBound fs.length K)
    (fun j => (bound.1 j).mono (Nat.sub_le _ _)) _ i
  rw [size_disj]
  have error := bound.2
  change 4+1+_ ≤ _
  have five : 5 ≤ rowBound fs.length K := by unfold rowBound; omega
  omega

theorem initial_steps (fs : List Formula) (h K : Nat) :
    (initialFrame fs h K).code.size ≤ stateWidth fs.length K := by
  simpa using vector_steps (width fs.length h K) (stateWidth fs.length K)
    (fun i => Expr.constant (projection (DLDS.Flow.Semantic.BranchingGrid.initialState fs K h)
      (decide (K < fs.length)) i)) #[] 1 (by intros; rfl)

theorem runFrames_steps (fs : List Formula) (h K : Nat) (rows : List (Fin h))
    (frame : Frame fs.length K (width fs.length h K)) :
    (runFrames fs h K rows frame).code.size ≤
      frame.code.size+rows.length*(stateWidth fs.length K*rowBound fs.length K) := by
  induction rows generalizing frame with
  | nil => simp [runFrames]
  | cons row rest ih =>
    have next := advance_steps fs h K row frame
    have tail := ih (advance fs h K row frame)
    simp only [runFrames, List.length_cons]
    nlinarith

theorem finalFrame_steps (fs : List Formula) (h K : Nat) :
    (finalFrame fs h K).code.size ≤ stateWidth fs.length K*(1+h*rowBound fs.length K) := by
  have all := runFrames_steps fs h K (List.finRange h) (initialFrame fs h K)
  have initial := initial_steps fs h K
  simp only [List.length_finRange] at all
  unfold finalFrame
  nlinarith

end DLDS.ProofSearch.GridSearch

end
section
namespace DLDS.ProofSearch.GridSearch
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared

theorem acceptance_size {scope : Nat} (fs : List Formula) (goal : Formula)
    (slot : Slot fs.length (Expr scope)) (small : slot.SizeBound 1) :
    (acceptanceExpression fs goal slot).size ≤ 5+10*fs.length := by
  have lookup := size_lookup slot.formula (fun i => Expr.constant (decide (fs.get i = goal)))
    1 1 small.2.1 (by intro i; rfl)
  have all := size_all ((List.finRange fs.length).map fun i => Expr.neg (slot.dependency i)) 2 (by
    intro x hx
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp hx
    have := small.2.2 i
    simp only [Expr.size]; omega)
  simp only [List.length_map, List.length_finRange] at all
  simp only [acceptanceExpression, Expr.size]
  have := small.1
  omega


end DLDS.ProofSearch.GridSearch

end
