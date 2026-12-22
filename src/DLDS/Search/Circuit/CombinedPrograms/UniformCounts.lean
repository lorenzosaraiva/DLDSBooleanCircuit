import DLDS.Search.Circuit.CombinedPrograms.BankWeights
import DLDS.Search.Circuit.CombinedPrograms.ComponentWeights

namespace DLDS.Search.Circuit.Permitted
open Shared
set_option maxRecDepth 10000

private theorem map_constant_sum {α β : Type} (xs : List α) (es : α → List β) (cost : β → Nat) :
    ((xs.flatMap es).map cost).sum = (xs.map fun x => ((es x).map cost).sum).sum := by
  induction xs <;> simp_all

private theorem repeated_block {α β : Type} (k : Nat) (e : α) (f : α → List β) (cost : β → Nat) :
    (((List.replicate k e).flatMap f).map cost).sum = k*((f e).map cost).sum := by
  rw [map_constant_sum]
  simp [List.sum_replicate_nat]

/-- The number of premise-slot tuples used by one rule at the given bank lengths. -/
def inputTuples (length : Vertex → Nat) : DLDS.Flow.ProductionRows.Production → Nat
  | .hyp _ => 1
  | .intro _ u _ => length u.port
  | .elim major minor _ => length major.port * length minor.port

private theorem repeated_rule {F I} (basis : Fin F → Formula) (d : Graph) (v : Vertex)
    (rule : DLDS.Flow.ProductionRows.Production) (length : Vertex → Nat)
    (cost : RouteSlot 1 (1+(F+I)) → Nat) :
    ((ruleRouteSlots basis d (fun u => List.replicate (length u) (referenceSlot (1+(F+I)))) v rule).map cost).sum =
      inputTuples length rule * ((ruleRouteSlots basis d (fun _ => [referenceSlot (1+(F+I))]) v rule).map cost).sum := by
  cases rule with
  | hyp => simp [ruleRouteSlots,inputTuples]
  | intro a u ss =>
    simp only [ruleRouteSlots,repeated_block,List.flatMap_cons,List.flatMap_nil,List.append_nil,inputTuples]
  | elim a b ss =>
    simp only [ruleRouteSlots,repeated_block,List.flatMap_cons,List.flatMap_nil,List.append_nil,inputTuples]
    ring

private theorem uniform_map {n width} (es : List (RouteSlot n width)) (direct : ∀ e ∈ es, Direct e) :
    es.map (relocateRouteSlot (fun _ => (0 : Fin 1))) = List.replicate es.length (referenceSlot width) :=
  List.map_eq_replicate_iff.mpr (fun e h => direct_relocate e (direct e h))

theorem rule_sum {n F I} (basis : Fin F → Formula) (d : Graph)
    (bank : Vertex → List (RouteSlot n (1+(F+I)))) (v : Vertex) (rule : DLDS.Flow.ProductionRows.Production)
    (direct : ∀ u e, e ∈ bank u → Direct e)
    (cost : RouteSlot n (1+(F+I)) → Nat) (projected : RouteSlot 1 (1+(F+I)) → Nat)
    (h : ∀ e, projected (relocateRouteSlot (fun _ => (0 : Fin 1)) e) = cost e) :
    ((ruleRouteSlots basis d bank v rule).map cost).sum =
      inputTuples (fun u => (bank u).length) rule *
        ((ruleRouteSlots basis d (fun _ => [referenceSlot _]) v rule).map projected).sum := by
  have eq := congrArg (fun es => (es.map projected).sum)
    (relocate_rule (fun _ => (0 : Fin 1)) basis d bank v rule)
  simp only [List.map_map,Function.comp_def,h,uniform_map _ (direct _)] at eq
  exact eq.trans (repeated_rule basis d v rule _ projected)

private theorem map_one {α} (xs : List α) : (xs.map (fun _ => 1)).sum = xs.length := by
  induction xs <;> simp_all [Nat.add_comm]

/-- Expand one representative of each authorized production, weighting it by its premise multiplicity. -/
def rawCount {F I : Nat} (w : InstructionWeight) (basis : Fin F → Formula) (d : Graph)
    (rows : DLDS.Flow.ProductionRows.ProductionEntries) (length : Vertex → Nat) (v : Vertex) : Nat × Nat :=
  rows.foldr (fun (u,rule) tail =>
    if u == v && DLDS.Flow.ProductionRows.authorizedB d v rule then
      let k := inputTuples length rule
      if k == 0 then tail else
        let block := ruleRouteSlots basis d (fun _ => [referenceSlot (1+(F+I))]) v rule
        (k*block.length+tail.1,k*(block.map w.slotWeight).sum+tail.2)
    else tail) (0,0)

theorem rawCount_eq {n F I} (w : InstructionWeight) (basis : Fin F → Formula) (d : Graph)
    (rows : DLDS.Flow.ProductionRows.ProductionEntries) (bank : Vertex → List (RouteSlot n (1+(F+I))))
    (v : Vertex) (direct : ∀ u e, e ∈ bank u → Direct e) :
    rawCount (I:=I) w basis d rows (fun u => (bank u).length) v =
    ((rawRouteSlots basis d rows bank v).length, ((rawRouteSlots basis d rows bank v).map w.slotWeight).sum) := by
  induction rows with
  | nil => rfl
  | cons ur rows ih =>
    obtain ⟨u,rule⟩ := ur
    have n := rule_sum basis d bank v rule direct (fun _ => 1) (fun _ => 1) (fun _ => rfl)
    simp only [map_one] at n
    have cost := rule_sum basis d bank v rule direct w.slotWeight w.slotWeight (fun _ => relocate_slot_weight ..)
    by_cases authorized : (u == v && DLDS.Flow.ProductionRows.authorizedB d v rule) = true
    · by_cases zero : inputTuples (fun u => (bank u).length) rule = 0 <;>
        simp only [rawCount,List.foldr_cons,authorized,ite_true,rawRouteSlots,List.flatMap_cons,
          List.length_append,List.map_append,List.sum_append,n,cost,beq_iff_eq,zero,ite_false,Nat.zero_mul,Nat.zero_add] at *
      all_goals first | exact ih | rw [ih]
    · simpa only [rawCount,List.foldr_cons,authorized,ite_false,rawRouteSlots,List.flatMap_cons,List.nil_append] using ih
end DLDS.Search.Circuit.Permitted
