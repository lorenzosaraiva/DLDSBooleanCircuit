import DLDS.Search.Circuit.CombinedPrograms.InstructionWork
import DLDS.Search.Circuit.Permitted.BankBounds
import DLDS.Search.Circuit.Permitted.Production

open DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Search.Circuit.Permitted
open Shared
set_option maxRecDepth 10000

private theorem relocate_all {n m} (f : Fin n → Fin m) (es : List (Expr n)) :
    relocate f (Expr.all es) = Expr.all (es.map (relocate f)) := by
  induction es with
  | nil => rfl
  | cons a es ih => change (relocate f a).conj (relocate f (Expr.all es)) = _; rw [ih]; rfl

private theorem relocate_any {n m} (f : Fin n → Fin m) (es : List (Expr n)) :
    relocate f (Expr.any es) = Expr.any (es.map (relocate f)) := by
  induction es with
  | nil => rfl
  | cons a es ih => change (relocate f a).disj (relocate f (Expr.any es)) = _; rw [ih]; rfl

private theorem lift_packed {n m F I} (f : Fin n → Fin m) (live : Expr n) (mask : Fin F → Expr n)
    (word : Fin I → Expr n) :
    relocateRouteSlot f (packRouteSlot live mask word) =
      packRouteSlot (relocate f live) (fun i => relocate f (mask i)) (fun i => relocate f (word i)) := by
  simp only [packRouteSlot,relocateRouteSlot,RouteSlot.mk.injEq,true_and]
  funext i
  refine Fin.addCases ?_ (Fin.addCases ?_ ?_) i <;> intro j <;>
    simp only [Fin.addCases_left,Fin.addCases_right,relocate]

private theorem lift_field {n m k} (f : Fin n → Fin m) (a b : Fin k → Expr n) :
    relocate f (fieldEqual a b) = fieldEqual (fun i => relocate f (a i)) (fun i => relocate f (b i)) := by
  simp only [fieldEqual,relocate_all,List.map_map,Expr.equivalent,Expr.disj,Function.comp_def,relocate]

private theorem lift_lookup {n m k} (f : Fin n → Fin m) (a : Fin k → Expr n) (v : List Bool) :
    relocate f (indexedLookup a v) = indexedLookup (fun i => relocate f (a i)) v := by
  simp only [indexedLookup,lookupBit,relocate_any,List.map_map,Function.comp_def,relocate,lift_field]

private theorem lift_guard {n m F} (f : Fin n → Fin m) (basis : Fin F → Formula) (a : Fin F → Expr n) (e : Deduction) :
    relocate f (dependencyGuard basis a e) = dependencyGuard basis (fun i => relocate f (a i)) e := by
  have p (phi : Formula) : relocate f (formulaPresent basis a phi) = formulaPresent basis (fun i => relocate f (a i)) phi := by
    simp only [formulaPresent,relocate_any,List.map_map,Function.comp_def,apply_ite,relocate]
  by_cases h : e.DEPENDENCY.isEmpty <;>
    simp only [dependencyGuard,h,ite_true,ite_false,relocate,relocate_all,List.map_map,Function.comp_def,p,apply_ite,Bool.false_eq_true,ite_false]

private theorem lift_unary {n m F I} (f : Fin n → Fin m) (basis : Fin F → Formula) (d : Graph)
    (edge : Deduction) (a : Formula) (x : RouteSlot n (1+(F+I))) :
    relocateRouteSlot f (unaryRouteSlot basis d edge a none true x) =
      unaryRouteSlot basis d edge a none true (relocateRouteSlot f x) := by
  simp only [unaryRouteSlot]
  rw [lift_packed]
  simp only [relocate,lift_guard,consumeValid,consumeBit,lift_lookup,
    routeSlotMask,routeSlotResidual,relocateRouteSlot,maskClear,apply_ite]
  rfl

private theorem lift_binary {n m F I} (f : Fin n → Fin m) (basis : Fin F → Formula) (d : Graph)
    (e a : Deduction) (x y : RouteSlot n (1+(F+I))) :
    relocateRouteSlot f (binaryRouteSlot basis d e a none x y) =
      binaryRouteSlot basis d e a none (relocateRouteSlot f x) (relocateRouteSlot f y) := by
  simp only [binaryRouteSlot]
  rw [lift_packed]
  simp only [relocate_all,List.map_cons,List.map_nil,binaryAgreement,lift_field,
    consumeValid,consumeBit,lift_lookup,lift_guard,routeSlotMask,routeSlotResidual,mergeMasks,Expr.disj,relocate,relocateRouteSlot]
  rfl

private theorem lift_resume {n m F I} (f : Fin n → Fin m) (basis : Fin F → Formula) (d : Graph)
    (z : Bool) (seed : Seed Vertex) (x : RouteSlot n (1+(F+I))) :
    relocateRouteSlot f (resumeRouteSlot basis d z seed x) = resumeRouteSlot basis d z seed (relocateRouteSlot f x) := by
  simp only [resumeRouteSlot]
  rw [lift_packed]
  simp only [lift_field,routeSlotMask,routeSlotResidual,relocate,relocateRouteSlot]
  rfl

private theorem lift_continue {n m F I} (f : Fin n → Fin m) (basis : Fin F → Formula) (d : Graph)
    (z : Bool) (seeds : List (Seed Vertex)) (x : RouteSlot n (1+(F+I))) :
    (continueRouteSlots basis d z seeds x).map (relocateRouteSlot f) =
      continueRouteSlots basis d z seeds (relocateRouteSlot f x) := by
  simp only [continueRouteSlots,List.map_cons,List.map_map,Function.comp_def,lift_resume]

theorem relocate_rule {n m F I} (f : Fin n → Fin m) (basis : Fin F → Formula) (d : Graph)
    (bank : Vertex → List (RouteSlot n (1+(F+I)))) (v : Vertex) (rule : DLDS.Flow.ProductionRows.Production) :
    (ruleRouteSlots basis d bank v rule).map (relocateRouteSlot f) =
      ruleRouteSlots basis d (fun u => (bank u).map (relocateRouteSlot f)) v rule := by
  cases rule with
  | hyp seeds =>
    simp only [ruleRouteSlots,List.map_map,Function.comp_def,constantRouteSlot,relocateRouteSlot,relocate]
  | intro a u seeds =>
    simp only [ruleRouteSlots,List.map_flatMap,List.flatMap_map,Function.comp_def,lift_continue,lift_unary]
  | elim a b seeds =>
    simp only [ruleRouteSlots,List.map_flatMap,List.flatMap_map,Function.comp_def,lift_continue,lift_binary]

def referenceSlot (width : Nat) : RouteSlot 1 width := ⟨.bit 0,fun _ => .bit 0⟩

theorem direct_relocate {n width} (e : RouteSlot n width) (h : Direct e) :
    relocateRouteSlot (fun _ => (0 : Fin 1)) e = referenceSlot width := by
  obtain ⟨⟨i,hi⟩,hp⟩ := h
  obtain ⟨live,payload⟩ := e
  simp only [relocateRouteSlot,referenceSlot,RouteSlot.mk.injEq] at *
  exact ⟨by rw [hi]; rfl,funext fun j => by obtain ⟨b,h⟩ := hp j; rw [h]; rfl⟩

theorem relocate_weight {n m} (w : InstructionWeight) (f : Fin n → Fin m) (e : Expr n) :
    w.expressionWeight (relocate f e) = w.expressionWeight e := by
  induction e <;> simp_all [relocate,InstructionWeight.expressionWeight]

theorem relocate_slot_weight {n m width} (w : InstructionWeight) (f : Fin n → Fin m) (e : RouteSlot n width) :
    w.slotWeight (relocateRouteSlot f e) = w.slotWeight e := by simp [InstructionWeight.slotWeight,relocateRouteSlot,relocate_weight]

end DLDS.Search.Circuit.Permitted
