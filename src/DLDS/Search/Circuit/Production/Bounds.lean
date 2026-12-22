import DLDS.Search.Circuit.Permitted.BankBounds
import DLDS.Search.Circuit.Permitted.Growth
import DLDS.Search.Circuit.Permitted.PositionCompiler

 

open DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Search.Circuit.Permitted
open Shared
set_option maxHeartbeats 12000000

def resourceMass (productionList : DLDS.Flow.ProductionRows.ProductionEntries) :=
  (productionList.map fun e => 1+e.2.seeds.length).sum

def routeSlotBound (J R : Nat) := J*(R+1)^2
def routeSlotBudget (g F I : Nat) :=
  (F+2*I+2)*routeAllocation g F I+F+13*I+7
def rowBudget (J R g F I : Nat) :=
  routeSlotBound J R * routeSlotBudget g F I +
  (routeSlotBound J R)^2*(9*(1+(F+I))+4) +
  orderedWorkBound (routeSlotBound J R) R (1+(F+I))
def positionBudget (J R g F I : Nat) := rowBudget J R g F I+3+R*(13+2*F+2*I)+1


theorem rule_count_bound {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (v : Vertex)
    (p : DLDS.Flow.ProductionRows.Production) (R : Nat) (cap : ∀ u, (inputs u).length ≤ R) :
    (ruleRouteSlots basis d inputs v p).length ≤ (1+p.seeds.length)*(R+1)^2 := by
  rw [rule_routeSlot_count]
  cases p with
  | hyp ss =>
    simp only [Rule.seeds]
    have h := Nat.mul_le_mul_left (1+ss.length) (show 1 ≤ (R+1)^2 by exact Nat.one_le_iff_ne_zero.mpr (pow_ne_zero _ (by omega)))
    nlinarith
  | intro a u ss =>
    simp only [Rule.seeds]
    have := Nat.mul_le_mul_right (1+ss.length) (cap u.port)
    have h := Nat.mul_le_mul_left (1+ss.length) (show R ≤ (R+1)^2 by nlinarith)
    nlinarith
  | elim major minor ss =>
    simp only [Rule.seeds]
    have := Nat.mul_le_mul_right (1+ss.length) (Nat.mul_le_mul (cap major.port) (cap minor.port))
    have h := Nat.mul_le_mul_left (1+ss.length) (show R*R ≤ (R+1)^2 by nlinarith)
    nlinarith

theorem raw_count_bound {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (v : Vertex)
    (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (R : Nat) (cap : ∀ u, (inputs u).length ≤ R) :
    (rawRouteSlots basis d productionList inputs v).length ≤ routeSlotBound (resourceMass productionList) R := by
  induction productionList with
  | nil => simp [rawRouteSlots,resourceMass,routeSlotBound]
  | cons e es ih =>
    have rule := rule_count_bound basis d inputs v e.2 R cap
    simp only [rawRouteSlots,List.flatMap_cons,List.length_append]
    change (if _ then _ else []).length + (rawRouteSlots basis d es inputs v).length ≤ _
    simp only [resourceMass,List.map_cons,List.sum_cons,routeSlotBound] at *
    split <;> (try simp only [List.length_nil]) <;> nlinarith

theorem continue_work_bound {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (zero : Bool) (ss : List (Seed Vertex)) (base : RouteSlot n (1+(F+I))) (g : Nat)
    (bound : routeSlotWork base ≤ routeAllocation g F I)
    (e) (he : e ∈ continueRouteSlots basis d zero ss base) :
    routeSlotWork e ≤ routeSlotBudget g F I := by
  simp only [continueRouteSlots,List.mem_cons,List.mem_map] at he
  rcases he with rfl | ⟨seed,_,rfl⟩
  · dsimp [routeSlotBudget]; nlinarith
  · have h := resume_work basis d zero seed base
    have m := Nat.mul_le_mul_left (F+2*I+1) bound
    dsimp [routeSlotBudget]; nlinarith

theorem rule_work_bound {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (v : Vertex)
    (p : DLDS.Flow.ProductionRows.Production) (g : Nat)
    (zero : ∀ u e, e ∈ inputs u → ZeroWork e)
    (labels : ∀ u ∈ p.inputs, u.label.length ≤ g)
    (dictionary : ([]::graphWords d).length ≤ g)
    (e) (he : e ∈ ruleRouteSlots basis d inputs v p) :
    routeSlotWork e ≤ routeSlotBudget g F I := by
  cases p with
  | hyp ss =>
    obtain ⟨seed,_,rfl⟩ := List.mem_map.mp he
    rw [constantRouteSlot_work]
    dsimp [routeSlotBudget]; omega
  | intro a u ss =>
    obtain ⟨base,hbase,he⟩ := List.mem_flatMap.mp he
    exact continue_work_bound basis d _ ss _ g
      (unaryRouteSlot_work_le basis d (u.edge id v) a none true base g (zero _ _ hbase)
        (labels u (by simp [Rule.inputs])) dictionary) e he
  | elim major minor ss =>
    obtain ⟨em,hm,he⟩ := List.mem_flatMap.mp he
    obtain ⟨en,hn,he⟩ := List.mem_flatMap.mp he
    exact continue_work_bound basis d _ ss _ g
      (binaryRouteSlot_work_le basis d (minor.edge id v) (major.edge id v) none en em g
        (zero _ _ hn) (zero _ _ hm) (labels minor (by simp [Rule.inputs]))
        (labels major (by simp [Rule.inputs])) dictionary) e he

theorem raw_work_bound {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (v : Vertex)
    (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (g : Nat)
    (zero : ∀ u e, e ∈ inputs u → ZeroWork e)
    (labels : ∀ entry ∈ productionList, ∀ u ∈ entry.2.inputs, u.label.length ≤ g)
    (dictionary : ([]::graphWords d).length ≤ g)
    (e) (he : e ∈ rawRouteSlots basis d productionList inputs v) :
    routeSlotWork e ≤ routeSlotBudget g F I := by
  obtain ⟨entry,hm,he⟩ := List.mem_flatMap.mp he
  split at he
  · exact rule_work_bound basis d inputs v entry.2 g zero (labels entry hm) dictionary e he
  · contradiction

theorem orderedWorkBound_mono (a b c d width : Nat) (ha : a ≤ c) (hb : b ≤ d) :
    orderedWorkBound a b width ≤ orderedWorkBound c d width := by
  unfold orderedWorkBound
  gcongr

theorem production_allocation {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (v : Vertex)
    (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (R g : Nat)
    (cap : ∀ u, (inputs u).length ≤ R)
    (zero : ∀ u e, e ∈ inputs u → ZeroWork e)
    (labels : ∀ entry ∈ productionList, ∀ u ∈ entry.2.inputs, u.label.length ≤ g)
    (dictionary : ([]::graphWords d).length ≤ g) :
    Allocation (productionComponent basis d productionList inputs v) (rowBudget (resourceMass productionList) R g F I) := by
  intro code
  have total := assembly_allocation basis d productionList inputs v code
  have count := raw_count_bound basis d inputs v productionList R cap
  have workBound := sum_map_bound (rawRouteSlots basis d productionList inputs v) routeSlotWork
    (routeSlotBudget g F I) (raw_work_bound basis d inputs v productionList g zero labels dictionary)
  have own : ((inputs v).map routeSlotWork).sum = 0 := by
    apply List.sum_eq_zero
    intro x hx
    obtain ⟨e,he,rfl⟩ := List.mem_map.mp hx
    exact zero_routeSlotWork e (zero _ _ he)
  dsimp only at total
  rw [own] at total
  change (assembly basis d productionList inputs v code).2.size ≤ _
  apply total.trans
  dsimp only [rowBudget]
  have costs : ((rawRouteSlots basis d productionList inputs v).map routeSlotWork).sum ≤
      routeSlotBound (resourceMass productionList) R * routeSlotBudget g F I :=
    workBound.trans (Nat.mul_le_mul_right _ count)
  have ordering := orderedWorkBound_mono _ _ _ _ (1+(F+I)) count (cap v)
  have square : (rawRouteSlots basis d productionList inputs v).length^2*(9*(1+(F+I))+4) ≤
      (routeSlotBound (resourceMass productionList) R)^2*(9*(1+(F+I))+4) := by gcongr
  omega

end DLDS.Search.Circuit.Permitted
