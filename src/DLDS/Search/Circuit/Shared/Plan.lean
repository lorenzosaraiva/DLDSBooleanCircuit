import DLDS.Search.Circuit.Shared.Flags

 

open DLDS.Flow.Routes
namespace DLDS.Search.Circuit.Shared

set_option maxHeartbeats 30000000
set_option maxRecDepth 100000

structure Represents {F I : Nat} (basis : Fin F → Formula) (words : List ColourPath)
    (state : Bits) (entries : List (Registers (1 + (F + I)))) (routes : List _root_.DLDS.Flow.Routes.Route) : Prop where
  fitting : ∀ r ∈ routes, RouteFits basis words r
  bits : selected (values entries state) = routes.map (routeBits (I := I) basis words)

theorem Represents.encodes {F I : Nat} {basis : Fin F → Formula} {words state entries routes}
    (represented : Represents (I := I) basis words state entries routes) (scope : Nat)
    (bounded : Bounded entries scope) (capacity : ([] :: words).length ≤ 2 ^ I) :
    Encodes basis words state (entries.map fun e => e.expressions scope) routes := by
  apply encodes_from_bits _ _ _ _ _ capacity represented.fitting
  rw [expressions_values _ _ _ bounded, represented.bits]

theorem Represents.stable {F I : Nat} {basis : Fin F → Formula} {words entries routes before after}
    (represented : Represents (I := I) basis words (memory base before state) entries routes)
    (extension : Extends before after) (bounded : Bounded entries (base + before.size)) :
    Represents basis words (memory base after state) entries routes := by
  refine ⟨represented.fitting, ?_⟩
  rw [values_stable entries extension base state bounded, represented.bits]

theorem memory_input_expression {n : Nat} (code : Store) (e : Expr n) (state : Bits) :
    e.value (memory n code state) = e.value state := by
  apply Expr.value_congr
  intro wire
  exact (assemble n code.toList).preserves_before state wire.val wire.isLt

theorem input_encodes {n F I : Nat} (basis : Fin F → Formula) (words : List ColourPath)
    (entries : List (RouteSlot n (1 + (F + I)))) (routes : List _root_.DLDS.Flow.Routes.Route) (state : Bits)
    (code : Store) (capacity : ([] :: words).length ≤ 2 ^ I)
    (encoded : Encodes basis words state entries routes) :
    Encodes basis words (memory n code state) entries routes := by
  apply encodes_from_bits _ _ _ _ _ capacity encoded.fitting
  rw [← encoded.bits]
  congr 1
  apply List.map_congr_left
  intro e _
  apply Prod.ext
  · exact memory_input_expression code e.live state
  · funext i
    exact memory_input_expression code (e.payload i) state

theorem routeSlots_represents {scope F I : Nat} (base : Nat) (basis : Fin F → Formula)
    (words : List ColourPath) (entries : List (RouteSlot scope (1 + (F + I))))
    (routes : List _root_.DLDS.Flow.Routes.Route) (code : Store) (space : scope ≤ base + code.size) (state : Bits)
    (encoded : Encodes basis words (memory base code state) entries routes) :
    let result := routeSlots base entries code
    Extends code result.2 ∧ Bounded result.1 (base + result.2.size) ∧
      Represents basis words (memory base result.2 state) result.1 routes := by
  obtain ⟨extension, bounded, same⟩ := routeSlots_correct base entries code space state
  exact ⟨extension, bounded, encoded.fitting, by rw [values, same, encoded.bits]⟩


end DLDS.Search.Circuit.Shared
