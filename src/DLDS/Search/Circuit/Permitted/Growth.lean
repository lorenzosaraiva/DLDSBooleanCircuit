import DLDS.Search.Circuit.Permitted.Assembly
import DLDS.Search.Circuit.Permitted.Selection
import DLDS.Search.Circuit.RouteAllocation
import DLDS.Search.Circuit.Shared.Bounds

 

open DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Search.Circuit.Permitted
open Shared
open scoped BigOperators


theorem rule_routeSlot_count {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (v : Vertex) (p : DLDS.Flow.ProductionRows.Production) :
    (ruleRouteSlots basis d inputs v p).length = match p with
      | .hyp seeds => seeds.length
      | .intro _ u seeds => (inputs u.port).length * (1+seeds.length)
      | .elim major minor seeds =>
          (inputs major.port).length * (inputs minor.port).length * (1+seeds.length) := by
  cases p <;> simp [ruleRouteSlots,continueRouteSlots,List.length_flatMap,Nat.mul_assoc,Nat.add_comm]


theorem field_work_le {n width : Nat} (e : RouteSlot n width) (i : Fin width) :
    work (e.payload i) ≤ routeSlotWork e := by
  have h : work (e.payload i) ≤ ∑ j, work (e.payload j) :=
    Finset.single_le_sum (f := fun j => work (e.payload j)) (fun j _ => Nat.zero_le _) (Finset.mem_univ i)
  exact h.trans (Nat.le_add_left _ _)

theorem resume_work {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (zero : Bool) (seed : Seed Vertex) (e : RouteSlot n (1+(F+I))) :
    routeSlotWork (resumeRouteSlot basis d zero seed e) ≤
      (F+2*I+1)*routeSlotWork e + 12*I+5 := by
  have live : work e.live ≤ routeSlotWork e := Nat.le_add_right _ _
  have mask : (∑ i : Fin F, work (routeSlotMask e i)) ≤ F * routeSlotWork e := by
    simpa using Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => field_work_le e (dependencyOffset I i))
  have residual := fieldEqual_work_le (routeSlotResidual e) (fun _ => Expr.constant false)
    (routeSlotWork e) 1 (fun i => field_work_le e (residualOffset F i)) (fun _ => by rfl)
  unfold resumeRouteSlot
  rw [packRouteSlot_work]
  simp only [work,Finset.sum_const,Finset.card_univ,Fintype.card_fin,smul_eq_mul]
  nlinarith

theorem assembly_allocation {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (inputs : Vertex → List (RouteSlot n (1+(F+I))))
    (v : Vertex) (code : Store) :
    let raw := rawRouteSlots basis d productionList inputs v
    (assembly basis d productionList inputs v code).2.size ≤ code.size +
      (raw.map routeSlotWork).sum + raw.length^2 * (9*(1+(F+I))+4) +
      ((inputs v).map routeSlotWork).sum + orderedWorkBound raw.length (inputs v).length (1+(F+I)) := by
  let raw := routeSlots n (rawRouteSlots basis d productionList inputs v) code
  let flagged := firstFlags n raw.1.length raw.1 raw.2
  let own := routeSlots n (inputs v) flagged.2
  have rawFacts := routeSlots_correct n (rawRouteSlots basis d productionList inputs v) code (by omega) (fun _ => false)
  have flags := firstFlags_correct n raw.1.length raw.1 raw.2 (fun _ => false) rawFacts.2.1
  have ownFacts := routeSlots_correct n (inputs v) flagged.2 (by omega) (fun _ => false)
  have ordering := orderedProductions_work n flagged.1 own.1 own.2
    (Bounded.weaken flags.2.1 (Nat.add_le_add_left ownFacts.1.size_le n)) ownFacts.2.1
  have flagWork := firstFlags_work n raw.1.length raw.1 raw.2 rawFacts.2.1
  have rawWork := routeSlots_work n (rawRouteSlots basis d productionList inputs v) code
  have ownWork := routeSlots_work n (inputs v) flagged.2
  have rawLength : raw.1.length = (rawRouteSlots basis d productionList inputs v).length := routeSlots_length _ _ _
  have flagsLength : flagged.1.length = raw.1.length := firstFlags_length _ _ _ _
  have ownLength : own.1.length = (inputs v).length := routeSlots_length _ _ _
  change own.2.size = flagged.2.size + ((inputs v).map routeSlotWork).sum at ownWork
  change raw.2.size = code.size + ((rawRouteSlots basis d productionList inputs v).map routeSlotWork).sum at rawWork
  change (orderedProductions n flagged.1 own.1 own.2).2.size ≤ _
  conv_rhs at ordering => rw [flagsLength,rawLength,ownLength]
  change flagged.2.size ≤ raw.2.size + raw.1.length * raw.1.length * (9*(1+(F+I))+4) at flagWork
  rw [rawLength] at flagWork
  nlinarith

def Allocation {n : Nat} (c : Component n) (bound : Nat) : Prop :=
  ∀ code, (c.build code).2.size ≤ code.size + bound

theorem allocation_expression {n : Nat} (e : Expr n) : Allocation (.ofExpr e) (work e) := by
  intro code
  exact le_of_eq (expression_work n e code)

theorem allocation_and {n : Nat} (a b : Component n)
    (ha : Allocation a A) (hb : Allocation b B) : Allocation (a.and b) (A+B+1) := by
  intro code
  have left := ha code
  have right := hb (a.build code).2
  simp only [DLDS.Search.Circuit.Permitted.Component.and,DLDS.Search.Circuit.Permitted.Component.combine,expression_work,work]
  omega

theorem allocation_or {n : Nat} (a b : Component n)
    (ha : Allocation a A) (hb : Allocation b B) : Allocation (a.or b) (A+B+4) := by
  intro code
  have left := ha code
  have right := hb (a.build code).2
  simp only [DLDS.Search.Circuit.Permitted.Component.or,DLDS.Search.Circuit.Permitted.Component.combine,expression_work,work_disj,work]
  omega

theorem allocation_not {n : Nat} (a : Component n) (ha : Allocation a A) :
    Allocation a.not (A+1) := by
  intro code
  have bound := ha code
  simp only [DLDS.Search.Circuit.Permitted.Component.not,expression_work,work]
  omega

theorem allocation_any {n : Nat} (entries : List (Component n)) (bounds : List Nat)
    (h : List.Forall₂ Allocation entries bounds) :
    Allocation (DLDS.Search.Circuit.Permitted.Component.any entries) (1+bounds.sum+4*entries.length) := by
  induction h with
  | nil => exact allocation_expression (.constant false)
  | @cons head cost entries bounds h hs ih =>
    have bound := allocation_or head _ h ih
    simpa only [DLDS.Search.Circuit.Permitted.Component.any,List.sum_cons,List.length_cons] using
      (show Allocation (head.or (DLDS.Search.Circuit.Permitted.Component.any entries)) (1+(cost+bounds.sum)+4*(entries.length+1)) from
        by convert bound using 1 <;> omega)

theorem selector_work_le {n width : Nat} (wires : Fin width → Fin n) (key : Nat) :
    work (selector wires key) ≤ 1+2*width := by
  unfold selector equalConstant
  rw [work_all]
  have bound := sum_map_bound (List.finRange width)
    (fun i => work (if (BitVec.ofNat width key).getLsbD i.val then Expr.bit (wires i) else .neg (.bit (wires i)))) 1
    (by intro i _; dsimp only; split <;> simp [work])
  simp only [List.length_map,List.length_finRange,List.map_map,Function.comp_def] at *
  omega

theorem allocation_select {n width : Nat} (wires : Fin width → Fin n)
    (entries : List (Component n)) (bound : Nat) (h : ∀ c ∈ entries, Allocation c bound) :
    Allocation (selectComponent wires entries) (1+entries.length*(bound+2*width+6)) := by
  let selected := List.ofFn fun i : Fin entries.length =>
    (DLDS.Search.Circuit.Permitted.Component.ofExpr (selector wires i.val)).and entries[i]
  have paired : List.Forall₂ Allocation selected (List.replicate entries.length (bound+2*width+2)) := by
    apply List.forall₂_of_length_eq_of_get (by simp [selected])
    intro i hi hj
    have ib : i < entries.length := by simpa [selected] using hi
    simp only [selected,List.get_eq_getElem,List.getElem_ofFn,List.getElem_replicate]
    have selectorBound : Allocation (DLDS.Search.Circuit.Permitted.Component.ofExpr (selector wires i)) (1+2*width) := by
      intro code
      exact (allocation_expression (selector wires i) code).trans
        (Nat.add_le_add_left (selector_work_le wires i) _)
    convert allocation_and _ _ selectorBound (h entries[i] (List.getElem_mem ib)) using 1 <;> omega
  have answer := allocation_any selected _ paired
  change Allocation (DLDS.Search.Circuit.Permitted.Component.any selected) _
  convert answer using 1
  simp only [List.sum_replicate_nat,selected,List.length_ofFn]
  ring

end DLDS.Search.Circuit.Permitted
