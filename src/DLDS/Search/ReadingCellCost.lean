import DLDS.Search.StructuredReadingOracle
import DLDS.Search.SeedSelection
 

namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared DLDS.Search.Circuit.Permitted DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
set_option maxHeartbeats 2000000

/-- Cost of selecting a field by comparing its index with physical positions of a list. -/
def selectionWork (count width body : Nat) := 1+count*(11*width+6+body)

/-- Cost of decoding a possibly absent premise entry and dispatching on its vertex. -/
def premiseWork (T w body : Nat) := 2*(selectionWork T w 1+1)+selectionWork T w body+body+7

/-- Cost per output bit, using the larger of the direct and factored route-field allowances. -/
def bitWork (T S F I w : Nat) :=
  let B := fieldAllowance F I
  let slot := (F+I+4)*(B+2)+32
  selectionWork T w (24+premiseWork T w (premiseWork T w (selectionWork (4*(S+1)) w slot)))

private theorem match_cost {n k} (x : Fin k → Expr n) (z : ∀ i, work (x i)=0) (i : Nat) :
    work (indexMatch x i) ≤ 11*k+1 := by
  unfold indexMatch; split
  · exact (fieldEqual_constant_work _ _ z).le
  · simp [work]

private theorem selection_cost {n k} (xs : List α) (x : Fin k → Expr n) (z : ∀ i, work (x i)=0)
    (f : Nat → α → Expr n) (bound : Nat) (hf : ∀ i a, a ∈ xs → work (f i a) ≤ bound) :
    work (indexSelect xs x f) ≤ selectionWork xs.length k bound := by
  let ys := List.ofFn (fun i : Fin xs.length => (indexMatch x i).conj (f i xs[i]))
  have cap := sum_map_bound ys work (11*k+1+bound+1) (by
    intro e he
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp he
    exact Nat.add_le_add_right (Nat.add_le_add (match_cost x z i) (hf i xs[i] (List.getElem_mem ..))) 1)
  change work (Expr.any ys) ≤ _
  rw [work_any]; simp only [ys,List.length_ofFn] at cap ⊢
  unfold selectionWork; nlinarith

private theorem premise_cost {n w Q} (productionList : _root_.DLDS.Flow.ProductionList) (x : Fin ((w+Q)+1+1) → Expr n)
    (z : ∀ i, work (x i)=0) (f : Option Vertex → Expr n) (b) (cap : ∀ v, work (f v) ≤ b) :
    work (withVertex (w:=w) (Q:=Q) productionList x f) ≤ premiseWork productionList.length w b := by
  let field := fun i : Fin w => x ((i.castAdd Q).succ.succ)
  have a := selection_cost productionList field (fun i => z _) (fun _ _ => .constant true) 1 (by intros; rfl)
  have bnd := selection_cost productionList field (fun i => z _) (fun _ e => f (some e.1)) b (fun i e _ => cap _)
  unfold withVertex
  apply (branch_work ..).trans
  change 2*(work (x _)+work (indexSelect productionList field (fun _ _ => .constant true))+1) + _ + _ + 7 ≤ _
  rw [z]; unfold premiseWork; have := cap none; dsimp only [field] at *; omega

private theorem output_cost {n F I w} (d : Graph) (v : Vertex) (i : Nat) (b : Fin (1+(F+I)) → Expr n)
    (B : Nat) (cap : ∀ j, work (b j) ≤ B) (out : Fin (resultWidth F I w)) :
    work (outputBit d v i b out) ≤ (F+I+2)*(B+2)+25 := by
  have group {k} (fields : Fin k → Expr n) (small : ∀ i, work (fields i) ≤ B) :
      work (Expr.all ((List.finRange k).map (fun j => (fields j).neg))) ≤ 1+k*(B+2) := by
    rw [work_all]
    simp only [List.length_map,List.length_finRange,List.map_map,Function.comp_def]
    have sum := sum_map_bound (List.finRange k) (fun j => work (fields j).neg) (B+1) (fun j _ => Nat.add_le_add_right (small j) 1)
    simp only [List.length_finRange] at sum; nlinarith
  have left := group (fun i : Fin F => b (dependencyOffset I i)) (fun i => cap _)
  have right := group (fun i : Fin I => b (residualOffset F i)) (fun i => cap _)
  refine Fin.cases ?_ (fun o => Fin.cases ?_ (fun q => Fin.addCases (fun a => ?_) (fun a => ?_) q) o) out <;>
    simp only [outputBit,Fin.cases_zero,Fin.cases_succ,Fin.addCases_left,Fin.addCases_right]
  · simp only [rootExpr,List.map_cons,List.map_nil,Expr.any,Expr.all,List.foldr,work,work_disj]
    first | nlinarith | skip
    all_goals simp only [Expr.all] at left right; nlinarith
  · simp only [work]; omega
  · simp only [work]; omega
  · have := cap a; nlinarith

private theorem entry_cost {n F I w} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production) (idx S : Nat)
    (sj : p.seeds.length ≤ S)
    (j : Fin w → Expr n) (l r : Option Vertex) (a b : Fin (1+(F+I)) → Expr n) (out : Fin (resultWidth F I w))
    (jz : ∀ i, work (j i)=0) (az : ∀ i,work (a i)=0) (bz : ∀ i,work (b i)=0) :
    work (entryOutput basis d v p idx j l r a b out) ≤
        selectionWork (4*(S+1)) w ((F+I+4)*(fieldAllowance F I+2)+32) := by
  let inputs := fun u => (premises p (attached l a) (attached r b) u).map fun x => (⟨.constant true,x⟩ : RouteSlot n _)
  have short u : (inputs u).length ≤ 1 := by simpa [inputs] using premises_short p (attached l a) (attached r b) u
  have zero u x (hx : x ∈ inputs u) : LiveInput x := by
    obtain ⟨y,hy,rfl⟩ := List.mem_map.mp hx
    refine ⟨rfl,?_⟩
    have h : y=a ∨ y=b := by
      cases p <;> cases l <;> cases r <;> simp [premises,attached,atPort] at hy <;> (try split_ifs at hy) <;> simp_all
    rcases h with rfl|rfl <;> assumption
  let slots := ruleRouteSlots basis d inputs v p
  let B := fieldAllowance F I
  have size := rule_count_bound basis d inputs v p 1 short
  have len : slots.length ≤ 4*(S+1) := by change (ruleRouteSlots ..).length ≤ _; omega
  let evaluator := fun (_ : Nat) (x : RouteSlot n (1+(F+I))) =>
    let y := prepareSlot basis d v p inputs x
    y.live.conj (outputBit d v idx y.payload out)
  change work (indexSelect slots j evaluator) ≤ _
  apply (selection_cost slots j jz _ ((F+I+4)*(B+2)+32) ?_).trans
  · exact Nat.add_le_add_left (Nat.mul_le_mul_right _ len) 1
  · intro k x hx
    let y := prepareSlot basis d v p inputs x
    obtain ⟨live,pay⟩ := prepared_fields basis d v p inputs zero x hx
    have q := output_cost (w:=w) d v idx y.payload B pay out
    change work y.live + work (outputBit d v idx y.payload out)+1 ≤ _
    change work y.live ≤ B at live
    nlinarith

/-- Bound an output bit using the numbers of entries and slots, the basis width and the word capacity. -/
theorem cell_bit_work {n F I} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (w S : Nat)
    (slots : ∀ e ∈ productionList,e.2.seeds.length ≤ S)
    (x : Fin (2+2*w) → Expr n) (l r : Fin (resultWidth F I w) → Expr n) (out)
    (xz : ∀ j,work (x j)=0) (lz : ∀ j,work (l j)=0) (rz : ∀ j,work (r j)=0) :
    work (structuredCell (I:=I) basis d productionList w x l r out) ≤ bitWork productionList.length S F I w := by
  unfold structuredCell bitWork
  apply selection_cost _ _ (fun j => xz _) _ _ _
  intro idx e mem
  dsimp only
  split
  · simp only [work]
    let inner := selectionWork (4*(S+1)) w ((F+I+4)*(fieldAllowance F I+2)+32)
    apply Nat.le_trans (Nat.add_le_add_right (Nat.add_le_add (match_cost _ (fun j => xz _) _) (premise_cost productionList l lz _ (premiseWork productionList.length w inner) (fun lv =>
      premise_cost productionList r rz _ inner (fun rv =>
        entry_cost basis d e.1 e.2 idx S (slots e mem) _ lv rv _ _ out (fun j => xz _) (fun j => lz _) (fun j => rz _))))) 1)
    dsimp only [inner]; omega
  · simp only [work]; omega


/-- A closed polynomial in entry count T, slot allowance S and the layout dimensions. -/
def cellAllowance (T S F I w : Nat) :=
  1 + resultWidth F I w * (2 * bitWork T S F I w + 1)

/-- One closed cell allowance per reached position, plus the terminal link at height zero. -/
theorem structured_allocation {n F I} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (h w S)
    (wires : Fin (DLDS.Search.SelectorRegister.registerWidth h w) → Fin n)
    (slots : ∀ e ∈ productionList, e.2.seeds.length ≤ S)
    :
    (structuredComponent (I:=I) basis d productionList h w wires).program.code.length ≤
      (2^h-1)*cellAllowance productionList.length S F I w + (if h=0 then 1 else 0) := by
  apply (structured_size_with_empty basis d productionList h w wires).trans
  apply Nat.add_le_add_right
  apply Nat.mul_le_mul_left
  unfold structuredBudget templateBudget cellAllowance
  rw [Nat.add_comm 1]
  apply Nat.add_le_add_right
  apply (Finset.sum_le_sum (g:=fun _ => 2*bitWork productionList.length S F I w + 1) ?_).trans (by simp)
  intro j _
  exact Nat.add_le_add_right (Nat.mul_le_mul_left 2 (cell_bit_work basis d productionList w S slots _ _ _ j
    (fun _ => rfl) (fun _ => rfl) (fun _ => rfl))) 1


/-- Physical slot capacity of an entry with singleton premises. A derived entry has its ordinary slot before any seeded continuation. -/
def entrySlotCount : Production → Nat
  | .hyp ss => ss.length
  | .intro _ _ ss | .elim _ _ ss => ss.length+1

/-- Largest physical slot count at one table entry. The empty table needs no slot. -/
def productionListSlotCount (productionList : _root_.DLDS.Flow.ProductionList) := (productionList.map (fun e => entrySlotCount e.2)).foldr max 0

theorem seeds_le_productionList_slots {productionList : _root_.DLDS.Flow.ProductionList} {e} (he : e ∈ productionList) : e.2.seeds.length ≤ productionListSlotCount productionList := by
  have le : e.2.seeds.length ≤ entrySlotCount e.2 := by cases e.2 <;> simp [Rule.seeds,entrySlotCount]
  apply le.trans
  induction productionList with
  | nil => simp_all
  | cons a xs ih =>
    rcases List.mem_cons.mp he with rfl | he
    · exact Nat.le_max_left .. 
    · exact (ih he).trans (Nat.le_max_right ..)

theorem reading_cell_bound_with {n F I} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (h w)
    (wires : Fin (DLDS.Search.SelectorRegister.registerWidth h w) → Fin n) :
    (structuredComponent (I:=I) basis d productionList h w wires).program.code.length ≤
      (2^h-1)*cellAllowance productionList.length (productionListSlotCount productionList) F I w + (if h=0 then 1 else 0) :=
  structured_allocation basis d productionList h w _ wires (fun _ he => seeds_le_productionList_slots he)

/-- An ordinary polynomial in five independent natural variables. D is the number of representable words. -/
def slotPolynomial (T S F w D : Nat) :=
  let atoms := guardAllocation F F + lookupAllocation (2*D) D + 4
  let base := 32+(D+6)*(4*atoms+16)
  let fields := routeSlotBudget (F+D+2) F D + (D+4)*(4*base+20)
  let slot := (F+D+4)*(fields+2)+32
  let bit := selectionWork T w (24+premiseWork T w (premiseWork T w (selectionWork (4*(S+1)) w slot)))
  1+(w+(1+(F+D))+1+1)*(2*bit+1)

theorem allowance_le_slot_polynomial (T S F I w : Nat) :
    cellAllowance T S F I w ≤ slotPolynomial T S F w (2^I) := by
  let D := 2^I
  have le : I ≤ D := (Nat.lt_two_pow_self).le
  have lookup (g) : lookupAllocation g I ≤ lookupAllocation g D := by unfold lookupAllocation; gcongr
  have alloc (g) : routeAllocation g F I ≤ routeAllocation g F D := by
    unfold routeAllocation
    gcongr <;> first | exact le | apply lookup
  have raw (g) : routeSlotBudget g F I ≤ routeSlotBudget g F D := by
    unfold routeSlotBudget
    gcongr <;> first | exact le | apply alloc
  let atoms := guardAllocation F F + lookupAllocation (2*D) D + 4
  let base := 32+(D+6)*(4*atoms+16)
  let fields := routeSlotBudget (F+D+2) F D + (D+4)*(4*base+20)
  have ha : atomAllowance F I ≤ atoms := Nat.add_le_add_right (Nat.add_le_add_left (lookup (2*D)) _) _
  have hb : ordinaryAllowance F I ≤ base := by
    unfold ordinaryAllowance; dsimp only [base]; gcongr
  have hf : fieldAllowance F I ≤ fields := by
    unfold fieldAllowance continuedAllowance; dsimp only [fields]
    apply Nat.add_le_add (raw _) (Nat.mul_le_mul (Nat.add_le_add_right le 4) (Nat.add_le_add_right (Nat.mul_le_mul_left 4 hb) 20))
  have sel (t a b : Nat) (ab : a≤b) : selectionWork t w a≤selectionWork t w b :=
    Nat.add_le_add_left (Nat.mul_le_mul_left _ (Nat.add_le_add_left ab _)) _
  have pre (a b : Nat) (ab : a≤b) : premiseWork T w a ≤ premiseWork T w b :=
    Nat.add_le_add_right (Nat.add_le_add (Nat.add_le_add_left (sel T a b ab) _) ab) _
  let slot := (F+D+4)*(fields+2)+32
  have hs : (F+I+4)*(fieldAllowance F I+2)+32 ≤ slot :=
    Nat.add_le_add_right (Nat.mul_le_mul (Nat.add_le_add_right (Nat.add_le_add_left le F) 4) (Nat.add_le_add_right hf 2)) 32
  let bit := selectionWork T w (24+premiseWork T w (premiseWork T w (selectionWork (4*(S+1)) w slot)))
  have hbit : bitWork T S F I w ≤ bit :=
    sel _ _ _ (Nat.add_le_add_left (pre _ _ (pre _ _ (sel _ _ _ hs))) 24)
  have hr : resultWidth F I w ≤ resultWidth F D w := by unfold resultWidth; gcongr
  exact Nat.add_le_add_left (Nat.mul_le_mul hr (Nat.add_le_add_right (Nat.mul_le_mul_left 2 hbit) 1)) 1

/-- Even at fixed entry and layout widths, no function of those widths alone bounds this cell allowance for all authorized tables. -/
theorem no_span_free_allowance (b : Nat → Nat → Nat → Nat → Nat) :
    ∃ (d : Graph) (t : _root_.DLDS.Flow.ProductionList), (∀ e ∈ t, authorizedB d e.1 e.2 = true) ∧
      cellAllowance t.length (productionListSlotCount t) 1 1 1 > b t.length 1 1 2 := by
  let k := b 1 1 1 2
  let t := bitSeedProductions (fun _ : Fin k => false)
  refine ⟨seedGraph,t,?_,?_⟩
  · intro e he; simp [t,bitSeedProductions] at he
    subst e
    simpa using bitSeedProductions_authorized (fun _ : Fin k => false) 
  · have cnt : productionListSlotCount t = k := by simp [t,bitSeedProductions,productionListSlotCount,entrySlotCount]
    have len : t.length=1 := rfl
    rw [cnt,len]
    change k < cellAllowance 1 k 1 1 1
    norm_num [cellAllowance,bitWork,selectionWork,premiseWork,resultWidth,fieldAllowance,continuedAllowance,ordinaryAllowance,
      atomAllowance,routeSlotBudget,routeAllocation,guardAllocation,lookupAllocation] <;> omega


end DLDS.Search.ReadingOracle
