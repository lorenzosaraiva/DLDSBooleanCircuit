import DLDS.Search.Circuit.Production.Streams

 

open DLDS.Flow.Routes
namespace DLDS.Search.Circuit

set_option maxHeartbeats 12000000
set_option maxRecDepth 10000

def routeSlotMask {n F I : Nat} (e : RouteSlot n (1 + (F + I))) : Fin F → Expr n :=
  fun i => e.payload (dependencyOffset I i)
def routeSlotResidual {n F I : Nat} (e : RouteSlot n (1 + (F + I))) : Fin I → Expr n :=
  fun i => e.payload (residualOffset F i)

def packRouteSlot {n F I : Nat} (live : Expr n) (mask : Fin F → Expr n)
    (residual : Fin I → Expr n) : RouteSlot n (1 + (F + I)) :=
  ⟨live, Fin.addCases (fun _ => .constant true) (Fin.addCases mask residual)⟩

theorem routeSlotMask_correct {n F I : Nat} (basis : Fin F → Formula) (words : List ColourPath)
    (e : RouteSlot n (1 + (F + I))) (r : _root_.DLDS.Flow.Routes.Route) (state : Bits)
    (payload : (fun i => (e.payload i).value state) = routeBits (I := I) basis words r) :
    ∀ i, (routeSlotMask e i).value state = decide (basis i ∈ r.1) := by
  intro i
  simpa only [routeSlotMask, routeBits, encodeRoute, Slot.bit, dependencyOffset,
    Fin.addCases_right, Fin.addCases_left] using congrFun payload (dependencyOffset I i)

theorem routeSlotResidual_correct {n F I : Nat} (basis : Fin F → Formula) (words : List ColourPath)
    (e : RouteSlot n (1 + (F + I))) (r : _root_.DLDS.Flow.Routes.Route) (state : Bits)
    (payload : (fun i => (e.payload i).value state) = routeBits (I := I) basis words r) :
    ∀ i : Fin I, (routeSlotResidual e i).value state =
      (BitVec.ofNat I (([] :: words).idxOf r.2)).getLsbD i.val := by
  intro i
  simpa only [routeSlotResidual, routeBits, encodeRoute, Slot.bit, residualOffset,
    Fin.addCases_right] using congrFun payload (residualOffset F i)

theorem packRouteSlot_correct {n F I : Nat} (basis : Fin F → Formula) (words : List ColourPath)
    (live : Expr n) (mask : Fin F → Expr n) (residual : Fin I → Expr n) (r : _root_.DLDS.Flow.Routes.Route) (state : Bits)
    (maskValues : ∀ i, (mask i).value state = decide (basis i ∈ r.1))
    (residualValues : ∀ i : Fin I, (residual i).value state =
      (BitVec.ofNat I (([] :: words).idxOf r.2)).getLsbD i.val) :
    (fun i => ((packRouteSlot live mask residual).payload i).value state) = routeBits (I := I) basis words r := by
  funext i
  refine Fin.addCases ?_ (Fin.addCases ?_ ?_) i
  · intro j
    simp only [packRouteSlot, routeBits, encodeRoute, Slot.bit, Fin.addCases_left, Expr.value]
  · intro j
    simpa only [packRouteSlot, routeBits, encodeRoute, Slot.bit, Fin.addCases_right, Fin.addCases_left] using maskValues j
  · intro j
    simpa only [packRouteSlot, routeBits, encodeRoute, Slot.bit, Fin.addCases_right] using residualValues j

theorem consumeValid_word {n I : Nat} (input : Fin I → Expr n) (words : List ColourPath)
    (edge : Deduction) (word : ColourPath) (state : Bits) (member : word ∈ [] :: words)
    (capacity : ([] :: words).length ≤ 2 ^ I)
    (values : ∀ i : Fin I, (input i).value state =
      (BitVec.ofNat I (([] :: words).idxOf word)).getLsbD i.val) :
    (consumeValid input words edge).value state = (consume edge word).isSome := by
  let index : Fin ([] :: words).length := ⟨_, List.idxOf_lt_length_of_mem member⟩
  have correct := consumeValid_correct input words edge index state capacity values
  simpa only [index, List.idxOf_get] using correct

theorem consumeBit_word {n I : Nat} (input : Fin I → Expr n) (words : List ColourPath)
    (edge : Deduction) (word tail : ColourPath) (state : Bits) (member : word ∈ [] :: words)
    (capacity : ([] :: words).length ≤ 2 ^ I)
    (values : ∀ i : Fin I, (input i).value state =
      (BitVec.ofNat I (([] :: words).idxOf word)).getLsbD i.val)
    (consumed : consume edge word = some tail) :
    ∀ bit : Fin I, (consumeBit input words edge bit).value state =
      (BitVec.ofNat I (([] :: words).idxOf tail)).getLsbD bit.val := by
  intro bit
  let index : Fin ([] :: words).length := ⟨_, List.idxOf_lt_length_of_mem member⟩
  have correct := consumeBit_correct input words edge index bit state capacity values
  simpa only [index, List.idxOf_get, consumed, Option.map_some, Option.getD_some] using correct

theorem removed_fits {F : Nat} (basis : Fin F → Formula) (d : Graph) (r : _root_.DLDS.Flow.Routes.Route)
    (formula : Formula) (tail : ColourPath) (fits : RouteFits basis (graphWords d) r)
    (tailFits : tail ∈ [] :: graphWords d) : RouteFits basis (graphWords d) (depRemove r.1 formula, tail) := by
  refine ⟨depRemove_canonical _ _, ?_, tailFits⟩
  intro f member
  have present : f ∈ r.1 := by
    have both : f ∈ r.1 ∧ f ≠ formula := by simpa [depRemove, List.removeAll] using member
    exact both.1
  exact fits.2.1 f present

theorem combinedRoutes_fits {F : Nat} (basis : Fin F → Formula) (d : Graph) (left right : _root_.DLDS.Flow.Routes.Route)
    (tail : ColourPath) (a : RouteFits basis (graphWords d) left)
    (b : RouteFits basis (graphWords d) right) (tailFits : tail ∈ [] :: graphWords d) :
    RouteFits basis (graphWords d) (mergeDependencies left.1 right.1, tail) := by
  refine ⟨mergeDependencies_canonical _ _, ?_, tailFits⟩
  intro f member
  have present : f ∈ left.1 ∨ f ∈ right.1 := by simpa [mergeDependencies] using member
  exact present.elim (a.2.1 f) (b.2.1 f)

def unaryRoute (d : Graph) (edge : Deduction) (formula : Formula) (reseed : Option ColourPath)
    (extra : Bool) (r : _root_.DLDS.Flow.Routes.Route) : Option _root_.DLDS.Flow.Routes.Route :=
  if DLDS.Flow.SingleIntroductionReference.Guarded.guard d r.1 edge && extra then
    (consume edge r.2).map fun tail => (depRemove r.1 formula, reseed.getD tail)
  else none

def unaryRouteSlot {n F I : Nat} (basis : Fin F → Formula) (d : Graph) (edge : Deduction)
    (formula : Formula) (reseed : Option ColourPath) (extra : Bool)
    (e : RouteSlot n (1 + (F + I))) : RouteSlot n (1 + (F + I)) :=
  packRouteSlot
    (((e.live.conj (dependencyGuard basis (routeSlotMask e) edge)).conj (.constant extra)).conj
      (consumeValid (routeSlotResidual e) (graphWords d) edge))
    (maskClear basis formula (routeSlotMask e))
    (match reseed with
     | none => consumeBit (routeSlotResidual e) (graphWords d) edge
     | some word => fun i => .constant ((BitVec.ofNat I (([] :: graphWords d).idxOf word)).getLsbD i.val))

theorem unaryRouteSlot_inactive {n F I : Nat} (basis : Fin F → Formula) (d : Graph) (edge : Deduction)
    (formula : Formula) (reseed : Option ColourPath) (extra : Bool)
    (e : RouteSlot n (1 + (F + I))) (state : Bits) (inactive : e.live.value state = false) :
    Encodes basis (graphWords d) state [unaryRouteSlot basis d edge formula reseed extra e] [] := by
  apply Encodes.inactive _ .nil
  simp [unaryRouteSlot, packRouteSlot, Expr.value, inactive]

theorem unaryRouteSlot_correct {n F I : Nat} (basis : Fin F → Formula) (d : Graph) (edge : Deduction)
    (formula : Formula) (reseed : Option ColourPath) (extra : Bool)
    (e : RouteSlot n (1 + (F + I))) (r : _root_.DLDS.Flow.Routes.Route) (state : Bits)
    (live : e.live.value state = true) (fits : RouteFits basis (graphWords d) r)
    (payload : (fun i => (e.payload i).value state) = routeBits (I := I) basis (graphWords d) r)
    (capacity : ([] :: graphWords d).length ≤ 2 ^ I)
    (reseedFits : ∀ word, reseed = some word → word ∈ [] :: graphWords d) :
    Encodes basis (graphWords d) state [unaryRouteSlot basis d edge formula reseed extra e]
      (unaryRoute d edge formula reseed extra r).toList := by
  have maskValues := routeSlotMask_correct basis (graphWords d) e r state payload
  have indexValues := routeSlotResidual_correct basis (graphWords d) e r state payload
  have guardValue := dependencyGuard_correct basis (routeSlotMask e) r.1 edge d state maskValues fits.2.1
  have consumeValue := consumeValid_word (routeSlotResidual e) (graphWords d) edge r.2 state fits.2.2 capacity indexValues
  by_cases guarded : (DLDS.Flow.SingleIntroductionReference.Guarded.guard d r.1 edge && extra) = true
  · cases consumed : consume edge r.2 with
    | none =>
      simp only [unaryRoute, guarded, ite_true, consumed, Option.map_none, Option.toList_none]
      apply Encodes.inactive _ .nil
      simp [unaryRouteSlot, packRouteSlot, Expr.value, live, guardValue, consumeValue, consumed]
    | some tail =>
      have tailFits : tail ∈ [] :: graphWords d := graph_consume_closed d edge r.2 tail fits.2.2 consumed
      have outputFits : reseed.getD tail ∈ [] :: graphWords d := by
        cases reseed with
        | none => exact tailFits
        | some word => exact reseedFits word rfl
      simp only [unaryRoute, guarded, ite_true, consumed, Option.map_some, Option.toList_some]
      apply Encodes.active _ (removed_fits basis d r formula _ fits outputFits) _ .nil
      · simp [unaryRouteSlot, packRouteSlot, Expr.value, live, guardValue, consumeValue, consumed, guarded]
      · apply packRouteSlot_correct
        · intro i
          rw [maskClear_value, maskValues, removal_mask]
        · cases reseed with
          | none => exact consumeBit_word _ _ edge r.2 tail state fits.2.2 capacity indexValues consumed
          | some word => intro i; rfl
  · have notGuarded : (DLDS.Flow.SingleIntroductionReference.Guarded.guard d r.1 edge && extra) = false := Bool.eq_false_iff.mpr guarded
    simp only [unaryRoute, notGuarded, Bool.false_eq_true, ite_false, Option.toList_none]
    apply Encodes.inactive _ .nil
    simp [unaryRouteSlot, packRouteSlot, Expr.value, live, guardValue, consumeValue, notGuarded]

def binaryRoute (d : Graph) (minor major : Deduction) (reseed : Option ColourPath)
    (left right : _root_.DLDS.Flow.Routes.Route) : Option _root_.DLDS.Flow.Routes.Route :=
  if DLDS.Flow.SingleIntroductionReference.Guarded.guard d left.1 minor && DLDS.Flow.SingleIntroductionReference.Guarded.guard d right.1 major then
    match consume minor left.2, consume major right.2 with
    | some p, some q => if reseed.isSome || decide (p = q) then
        some (mergeDependencies left.1 right.1, reseed.getD p) else none
    | _, _ => none
  else none

def binaryAgreement {n F I : Nat} (d : Graph) (minor major : Deduction) (reseed : Option ColourPath)
    (left right : RouteSlot n (1 + (F + I))) : Expr n :=
  match reseed with
  | some _ => .constant true
  | none => fieldEqual (consumeBit (routeSlotResidual left) (graphWords d) minor)
      (consumeBit (routeSlotResidual right) (graphWords d) major)

def binaryRouteSlot {n F I : Nat} (basis : Fin F → Formula) (d : Graph) (minor major : Deduction)
    (reseed : Option ColourPath) (left right : RouteSlot n (1 + (F + I))) : RouteSlot n (1 + (F + I)) :=
  packRouteSlot
    (Expr.all [left.live, right.live, dependencyGuard basis (routeSlotMask left) minor,
      dependencyGuard basis (routeSlotMask right) major,
      consumeValid (routeSlotResidual left) (graphWords d) minor,
      consumeValid (routeSlotResidual right) (graphWords d) major,
      binaryAgreement d minor major reseed left right])
    (mergeMasks (routeSlotMask left) (routeSlotMask right))
    (match reseed with
     | none => consumeBit (routeSlotResidual left) (graphWords d) minor
     | some word => fun i => .constant ((BitVec.ofNat I (([] :: graphWords d).idxOf word)).getLsbD i.val))


theorem binaryRouteSlot_correct {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (minor major : Deduction) (reseed : Option ColourPath) (left right : RouteSlot n (1 + (F + I)))
    (a b : _root_.DLDS.Flow.Routes.Route) (state : Bits)
    (leftLive : left.live.value state = true) (rightLive : right.live.value state = true)
    (aFits : RouteFits basis (graphWords d) a) (bFits : RouteFits basis (graphWords d) b)
    (leftPayload : (fun i => (left.payload i).value state) = routeBits (I := I) basis (graphWords d) a)
    (rightPayload : (fun i => (right.payload i).value state) = routeBits (I := I) basis (graphWords d) b)
    (capacity : ([] :: graphWords d).length ≤ 2 ^ I)
    (reseedFits : ∀ word, reseed = some word → word ∈ [] :: graphWords d) :
    Encodes basis (graphWords d) state [binaryRouteSlot basis d minor major reseed left right]
      (binaryRoute d minor major reseed a b).toList := by
  have am := routeSlotMask_correct basis (graphWords d) left a state leftPayload
  have bm := routeSlotMask_correct basis (graphWords d) right b state rightPayload
  have ai := routeSlotResidual_correct basis (graphWords d) left a state leftPayload
  have bi := routeSlotResidual_correct basis (graphWords d) right b state rightPayload
  have ag := dependencyGuard_correct basis (routeSlotMask left) a.1 minor d state am aFits.2.1
  have bg := dependencyGuard_correct basis (routeSlotMask right) b.1 major d state bm bFits.2.1
  have ac := consumeValid_word (routeSlotResidual left) (graphWords d) minor a.2 state aFits.2.2 capacity ai
  have bc := consumeValid_word (routeSlotResidual right) (graphWords d) major b.2 state bFits.2.2 capacity bi
  by_cases guards : (DLDS.Flow.SingleIntroductionReference.Guarded.guard d a.1 minor && DLDS.Flow.SingleIntroductionReference.Guarded.guard d b.1 major) = true
  · cases consumedA : consume minor a.2 with
    | none =>
      simp only [binaryRoute, guards, ite_true, consumedA, Option.toList_none]
      apply Encodes.inactive _ .nil
      simp [binaryRouteSlot, packRouteSlot, Expr.value_all, ac, consumedA]
    | some p =>
      cases consumedB : consume major b.2 with
      | none =>
        simp only [binaryRoute, guards, ite_true, consumedA, consumedB, Option.toList_none]
        apply Encodes.inactive _ .nil
        simp [binaryRouteSlot, packRouteSlot, Expr.value_all, bc, consumedB]
      | some q =>
        have pFits := graph_consume_closed d minor a.2 p aFits.2.2 consumedA
        have qFits := graph_consume_closed d major b.2 q bFits.2.2 consumedB
        have aBits := consumeBit_word (routeSlotResidual left) (graphWords d) minor a.2 p state aFits.2.2 capacity ai consumedA
        have bBits := consumeBit_word (routeSlotResidual right) (graphWords d) major b.2 q state bFits.2.2 capacity bi consumedB
        have agreement : (binaryAgreement d minor major reseed left right).value state =
            (reseed.isSome || decide (p = q)) := by
          cases reseed with
          | some word => rfl
          | none =>
            simp only [binaryAgreement, fieldEqual_value, funext aBits, funext bBits,
              bitFields_equal_iff, residual_agreement (graphWords d) p q pFits qFits capacity,
              Option.isSome_none, Bool.false_or]
        by_cases accepted : (reseed.isSome || decide (p = q)) = true
        · have outputFits : reseed.getD p ∈ [] :: graphWords d := by
            cases reseed with
            | none => exact pFits
            | some word => exact reseedFits word rfl
          simp only [binaryRoute, guards, ite_true, consumedA, consumedB, accepted, Option.toList_some]
          apply Encodes.active _ (combinedRoutes_fits basis d a b _ aFits bFits outputFits) _ .nil
          · simp [binaryRouteSlot, packRouteSlot, Expr.value_all, leftLive, rightLive, ag, bg,
              ac, bc, consumedA, consumedB, agreement, accepted, guards, Bool.and_assoc]
          · apply packRouteSlot_correct
            · intro i
              rw [mergeMasks_value, am, bm, combinedRoutes_mask]
            · cases reseed with
              | none => exact aBits
              | some word => intro i; rfl
        · simp only [binaryRoute, guards, ite_true, consumedA, consumedB, accepted, ite_false, Option.toList_none]
          apply Encodes.inactive _ .nil
          simp [binaryRouteSlot, packRouteSlot, Expr.value_all, agreement, accepted]
  · simp only [binaryRoute, guards, ite_false, Option.toList_none]
    apply Encodes.inactive _ .nil
    simp [binaryRouteSlot, packRouteSlot, Expr.value_all, ag, bg, guards, Bool.and_assoc]
    intro _ _ leftGuard rightGuard
    exact False.elim (guards (by simp [leftGuard, rightGuard]))

end DLDS.Search.Circuit
