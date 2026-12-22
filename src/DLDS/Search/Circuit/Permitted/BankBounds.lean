import DLDS.Search.Circuit.Permitted.Layout
import DLDS.Search.Circuit.RouteAllocation

 

open DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Search.Circuit.Permitted
open Shared
open scoped BigOperators

def Direct {n w : Nat} (e : RouteSlot n w) : Prop :=
  (∃ i, e.live = .bit i) ∧ ∀ j, ∃ i, e.payload j = .bit i

theorem direct_zero {n w : Nat} (e : RouteSlot n w) (h : Direct e) : ZeroWork e := by
  rcases h with ⟨⟨i,hi⟩,fields⟩
  refine ⟨by rw [hi]; rfl,?_⟩
  intro j
  obtain ⟨k,hk⟩ := fields j
  rw [hk]; rfl

theorem zero_routeSlotWork {n w : Nat} (e : RouteSlot n w) (h : ZeroWork e) :
    routeSlotWork e = 0 := by simp [routeSlotWork,h.1,h.2]

theorem lookup_pool {n w : Nat} (rows : List (Vertex × List (RouteSlot n w)))
    (v : Vertex) (R : Nat)
    (h : ∀ row ∈ rows, row.2.length ≤ R ∧ ∀ e ∈ row.2, Direct e) :
    (lookupRouteSlots rows v).length ≤ R ∧ ∀ e ∈ lookupRouteSlots rows v, Direct e := by
  induction rows with
  | nil => simp [lookupRouteSlots]
  | cons a rest ih =>
    by_cases same : a.1 == v
    · simpa [lookupRouteSlots,List.find?,same] using h a (by simp)
    · simpa [lookupRouteSlots,List.find?,same] using ih (fun row hm => h row (by simp [hm]))

theorem rowBank_pool (keys : List Vertex) (R F I : Nat) (v : Vertex) :
    (lookupRouteSlots (rowBank keys R F I) v).length ≤ R ∧
      ∀ e ∈ lookupRouteSlots (rowBank keys R F I) v, Direct e := by
  apply lookup_pool
  intro row hm
  obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hm
  constructor
  · simp [profileRouteSlots]
  · intro e he
    obtain ⟨slot,_,rfl⟩ := List.mem_map.mp he
    exact ⟨⟨_,rfl⟩,fun _ => ⟨_,rfl⟩⟩

theorem Layout.bank_pool {F} (l : Layout F) (shape : Fin l.shapes.length) (v : Vertex) :
    (l.bank shape v).length ≤ l.slots ∧ ∀ e ∈ l.bank shape v, Direct e := by
  have h := rowBank_pool l.shapes[shape].keys l.slots F l.wordBits v
  refine ⟨by simpa [DLDS.Search.Circuit.Permitted.Layout.bank] using h.1,?_⟩
  intro e he
  obtain ⟨a,ha,rfl⟩ := List.mem_map.mp he
  rcases h.2 a ha with ⟨⟨i,hi⟩,fields⟩
  refine ⟨⟨l.rowWire shape i,?_⟩,?_⟩
  · simp [relocateRouteSlot,hi,relocate]
  · intro j
    obtain ⟨i,hi⟩ := fields j
    exact ⟨l.rowWire shape i,by simp [relocateRouteSlot,hi,relocate]⟩

theorem Layout.bank_zero {F} (l : Layout F) (shape : Fin l.shapes.length) (v : Vertex)
    (e) (he : e ∈ l.bank shape v) : ZeroWork e := direct_zero e ((l.bank_pool shape v).2 e he)


theorem root_work {n F I : Nat} (entries : List (RouteSlot n (1+(F+I))))
    (zero : ∀ e ∈ entries, ZeroWork e) :
    work (rootExpr entries) = 3+entries.length*(13+2*F+2*I) := by
  have inner (e) (he : e ∈ entries) := zero e he
  simp only [rootExpr,work,work_any,work_all,List.map_map,Function.comp_def,List.length_map]
  have one : ∀ e ∈ entries,
      work (Expr.disj (.neg e.live)
        (.conj (Expr.all ((List.finRange F).map fun i => .neg (e.payload (dependencyOffset I i))))
          (Expr.all ((List.finRange I).map fun i => .neg (e.payload (residualOffset F i)))))) =
        8+2*F+2*I := by
    intro e he
    simp [work_disj,work,work_all,Function.comp_def,(zero e he).1,(zero e he).2]
    <;> omega
  have live : (entries.map (fun e => work e.live)).sum = 0 := by
    apply List.sum_eq_zero
    intro x hx
    obtain ⟨e,he,rfl⟩ := List.mem_map.mp hx
    exact (zero e he).1
  rw [live]
  have sums := List.map_congr_left one
  rw [sums]
  simp [List.sum_replicate_nat]
  ring

end DLDS.Search.Circuit.Permitted
