import DLDS.Search.Circuit.Production.Bounds

namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Permitted DLDS.Search.Circuit.Shared DLDS.Flow.ProductionFlow DLDS.Flow.Routes
set_option maxHeartbeats 2000000

def LiveInput {n q} (x : RouteSlot n q) := work x.live = 1 ∧ ∀ i, work (x.payload i) = 0

private theorem unary_input_bound {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (edge : Deduction) (formula : Formula) (reseed : Option ColourPath) (extra : Bool)
    (e : RouteSlot n (1 + (F + I))) (g : Nat) (zero : LiveInput e)
    (label : edge.DEPENDENCY.length ≤ g) (productionList : ([] :: graphWords d).length ≤ g) :
    routeSlotWork (unaryRouteSlot basis d edge formula reseed extra e) ≤ routeAllocation (g+2) F I := by
  have mz : ∀ i, work (routeSlotMask e i) = 0 := fun i => zero.2 _
  have rz : ∀ i, work (routeSlotResidual e i) = 0 := fun i => zero.2 _
  have guard := dependencyGuard_work_le basis (routeSlotMask e) edge g label mz
  have lookup : (1 + (graphWords d).length) * (11 * I + 7) + 1 ≤ lookupAllocation g I := by
    have t : 1 + (graphWords d).length ≤ g := by simpa only [List.length_cons, Nat.add_comm] using productionList
    exact Nat.add_le_add_right (Nat.mul_le_mul_right (11 * I + 7) t) 1
  have valid := consumeValid_work (routeSlotResidual e) (graphWords d) edge rz
  have mask : (∑ i, work (maskClear basis formula (routeSlotMask e) i)) ≤ F := by
    have h : ∀ i, work (maskClear basis formula (routeSlotMask e) i) ≤ 1 := by
      intro i; unfold maskClear; split <;> simp [work, mz]
    simpa using Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => h i)
  let fields : Fin I → Expr n := match reseed with
      | none => consumeBit (routeSlotResidual e) (graphWords d) edge
      | some word => fun i => .constant (BitVec.ofNat I (([] :: graphWords d).idxOf word))[i.val]
  have residualBound : (∑ i, work (fields i)) ≤ I * lookupAllocation g I := by
    apply le_trans (Finset.sum_le_sum (s := Finset.univ) (g := fun _ => lookupAllocation g I) ?_) (by simp)
    intro i _
    cases reseed <;> dsimp only [fields]
    · rw [consumeBit_work _ _ _ _ rz]; exact lookup
    · simp [work, lookupAllocation]
  unfold unaryRouteSlot
  rw [packRouteSlot_work]
  change work _ + 1 + (∑ i, work (maskClear basis formula (routeSlotMask e) i)) +
    (∑ i, work (fields i)) ≤ _
  simp only [work, zero.1, valid]
  dsimp [routeAllocation, guardAllocation, lookupAllocation] at *
  nlinarith

private theorem binary_input_bound {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (minor major : Deduction) (reseed : Option ColourPath)
    (left right : RouteSlot n (1 + (F + I))) (g : Nat) (hl : LiveInput left) (hr : LiveInput right)
    (lm : minor.DEPENDENCY.length ≤ g) (lg : major.DEPENDENCY.length ≤ g)
    (productionList : ([] :: graphWords d).length ≤ g) :
    routeSlotWork (binaryRouteSlot basis d minor major reseed left right) ≤ routeAllocation (g+2) F I := by
  have ml : ∀ i, work (routeSlotMask left i) = 0 := fun i => hl.2 _
  have mr : ∀ i, work (routeSlotMask right i) = 0 := fun i => hr.2 _
  have rl : ∀ i, work (routeSlotResidual left i) = 0 := fun i => hl.2 _
  have rr : ∀ i, work (routeSlotResidual right i) = 0 := fun i => hr.2 _
  have gl := dependencyGuard_work_le basis (routeSlotMask left) minor g lm ml
  have gr := dependencyGuard_work_le basis (routeSlotMask right) major g lg mr
  have lookup : (1 + (graphWords d).length) * (11 * I + 7) + 1 ≤ lookupAllocation g I := by
    have t : 1 + (graphWords d).length ≤ g := by simpa only [List.length_cons, Nat.add_comm] using productionList
    exact Nat.add_le_add_right (Nat.mul_le_mul_right (11 * I + 7) t) 1
  have vl := consumeValid_work (routeSlotResidual left) (graphWords d) minor rl
  have vr := consumeValid_work (routeSlotResidual right) (graphWords d) major rr
  have bl : ∀ i, work (consumeBit (routeSlotResidual left) (graphWords d) minor i) ≤ lookupAllocation g I := by
    intro i; rw [consumeBit_work _ _ _ _ rl]; exact lookup
  have br : ∀ i, work (consumeBit (routeSlotResidual right) (graphWords d) major i) ≤ lookupAllocation g I := by
    intro i; rw [consumeBit_work _ _ _ _ rr]; exact lookup
  have agreement : work (binaryAgreement d minor major reseed left right) ≤
      1 + I * (4 * lookupAllocation g I + 9) := by
    cases reseed
    · exact (fieldEqual_work_le _ _ _ _ bl br).trans (by ring_nf; rfl)
    · simp [binaryAgreement, work]
  have mask : (∑ i, work (mergeMasks (routeSlotMask left) (routeSlotMask right) i)) = 4 * F := by
    simp [mergeMasks, work_disj, ml, mr, Nat.mul_comm]
  let fields : Fin I → Expr n := match reseed with
      | none => consumeBit (routeSlotResidual left) (graphWords d) minor
      | some word => fun i => .constant ((BitVec.ofNat I (([] :: graphWords d).idxOf word)).getLsbD i.val)
  have residualBound : (∑ i, work (fields i)) ≤ I * lookupAllocation g I := by
    apply le_trans (Finset.sum_le_sum (s := Finset.univ) (g := fun _ => lookupAllocation g I) ?_) (by simp)
    intro i _
    cases reseed <;> dsimp only [fields]
    · exact bl i
    · simp [work, lookupAllocation]
  unfold binaryRouteSlot
  rw [packRouteSlot_work, mask, work_all]
  simp only [List.length_cons, List.length_nil, List.map_cons, List.map_nil,
    List.sum_cons, List.sum_nil, hl.1, hr.1, vl, vr]
  cases reseed <;> simp only [fields, work, consumeBit_work _ _ _ _ rl, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul] at residualBound ⊢
  all_goals
    have ag := agreement
    dsimp [lookupAllocation] at ag
    dsimp [routeAllocation, guardAllocation, lookupAllocation] at *
    nlinarith

theorem rule_input_work {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (v : Vertex)
    (p : DLDS.Flow.ProductionRows.Production) (g : Nat)
    (zero : ∀ u e, e ∈ inputs u → LiveInput e)
    (labels : ∀ u ∈ p.inputs, u.label.length ≤ g)
    (dictionary : ([]::graphWords d).length ≤ g)
    (e) (he : e ∈ ruleRouteSlots basis d inputs v p) :
    routeSlotWork e ≤ routeSlotBudget (g+2) F I := by
  cases p with
  | hyp ss =>
    obtain ⟨seed,_,rfl⟩ := List.mem_map.mp he
    rw [constantRouteSlot_work]
    dsimp [routeSlotBudget]; omega
  | intro a u ss =>
    obtain ⟨base,hbase,he⟩ := List.mem_flatMap.mp he
    exact continue_work_bound basis d _ ss _ (g+2)
      (unary_input_bound basis d (u.edge id v) a none true base g (zero _ _ hbase)
        (labels u (by simp [Rule.inputs])) dictionary) e he
  | elim major minor ss =>
    obtain ⟨em,hm,he⟩ := List.mem_flatMap.mp he
    obtain ⟨en,hn,he⟩ := List.mem_flatMap.mp he
    exact continue_work_bound basis d _ ss _ (g+2)
      (binary_input_bound basis d (minor.edge id v) (major.edge id v) none en em g
        (zero _ _ hn) (zero _ _ hm) (labels minor (by simp [Rule.inputs]))
        (labels major (by simp [Rule.inputs])) dictionary) e he


end DLDS.Search.ReadingOracle
