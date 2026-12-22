import DLDS.Search.Circuit.Production.Routes

 

open DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Search.Circuit.Permitted
set_option maxHeartbeats 12000000

def resumeRouteSlot {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (zero : Bool) (seed : Seed Vertex) (e : RouteSlot n (1 + (F + I))) :
    RouteSlot n (1 + (F + I)) :=
  packRouteSlot
    ((e.live.conj (.constant zero)).conj
      (fieldEqual (routeSlotResidual e) (fun _ => .constant false)))
    (routeSlotMask e)
    (fun i => .constant ((BitVec.ofNat I (([] :: graphWords d).idxOf seed.word)).getLsbD i.val))

def continueRouteSlots {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (zero : Bool) (seeds : List (Seed Vertex)) (e : RouteSlot n (1 + (F + I))) :=
  e :: seeds.map (fun seed => resumeRouteSlot basis d zero seed e)

theorem residual_empty {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (e : RouteSlot n (1 + (F + I))) (r : _root_.DLDS.Flow.Routes.Route) (state : Bits)
    (payload : (fun i => (e.payload i).value state) = routeBits (I := I) basis (graphWords d) r)
    (fits : RouteFits basis (graphWords d) r) (capacity : ([] :: graphWords d).length ≤ 2 ^ I) :
    (fieldEqual (routeSlotResidual e) (fun _ => .constant false)).value state = r.2.isEmpty := by
  rw [fieldEqual_value]
  have bits := routeSlotResidual_correct basis (graphWords d) e r state payload
  simp only [Expr.value]
  rw [funext bits]
  apply Bool.eq_iff_iff.mpr
  simp only [decide_eq_true_eq, List.isEmpty_iff]
  constructor
  · intro equal
    have val : BitVec.ofNat I (([] :: graphWords d).idxOf r.2) = 0 := by
      apply BitVec.eq_of_getLsbD_eq
      intro i h
      simpa using congrFun equal ⟨i,h⟩
    have number := congrArg BitVec.toNat val
    have bound := residual_index_bound (I := I) (graphWords d) r.2 fits.2.2 capacity
    simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt bound, BitVec.toNat_zero] at number
    have word := List.getElem?_idxOf fits.2.2
    rw [number] at word
    simpa using word.symm
  · intro empty
    simp [empty]

theorem continue_inactive {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (zero : Bool) (seeds : List (Seed Vertex)) (e : RouteSlot n (1 + (F + I)))
    (state : Bits) (inactive : e.live.value state = false) :
    Encodes basis (graphWords d) state (continueRouteSlots basis d zero seeds e) [] := by
  apply Encodes.inactive_all
  intro x member
  simp only [continueRouteSlots, List.mem_cons, List.mem_map] at member
  rcases member with rfl | ⟨seed,_,rfl⟩
  · exact inactive
  · simp [resumeRouteSlot, packRouteSlot, Expr.value, inactive]

theorem continue_correct {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (zero : Bool) (seeds : List (Seed Vertex)) (e : RouteSlot n (1 + (F + I)))
    (r : _root_.DLDS.Flow.Routes.Route) (state : Bits) (live : e.live.value state = true)
    (fits : RouteFits basis (graphWords d) r)
    (payload : (fun i => (e.payload i).value state) = routeBits (I := I) basis (graphWords d) r)
    (capacity : ([] :: graphWords d).length ≤ 2 ^ I)
    (seedFits : ∀ seed ∈ seeds, seed.word ∈ [] :: graphWords d) :
    Encodes basis (graphWords d) state (continueRouteSlots basis d zero seeds e)
      ((continuations zero r.2 seeds).map fun word => (r.1,word)) := by
  have empty := residual_empty basis d e r state payload fits capacity
  unfold continueRouteSlots continuations
  simp only [List.map_cons]
  apply Encodes.active live fits payload
  by_cases enabled : (zero && r.2.isEmpty) = true
  · simp only [enabled, ite_true, List.map_map]
    have all := Encodes.classical_bind (basis := basis) (words := graphWords d) (state := state) seeds
      (fun seed => [resumeRouteSlot basis d zero seed e])
      (fun seed => [(r.1,seed.word)]) (fun seed member => ?_)
    · simpa only [← List.map_eq_flatMap] using all
    apply Encodes.active (route := (r.1,seed.word)) _ ⟨fits.1,fits.2.1,seedFits seed member⟩ _ .nil
    · simp [resumeRouteSlot, packRouteSlot, Expr.value, live, empty, enabled]
    · apply packRouteSlot_correct
      · exact routeSlotMask_correct basis (graphWords d) e r state payload
      · intro i; rfl
  · simp only [enabled, ite_false, List.map_nil]
    apply Encodes.inactive_all
    intro x member
    obtain ⟨seed,_,rfl⟩ := List.mem_map.mp member
    simp [resumeRouteSlot, packRouteSlot, Expr.value, live, empty, Bool.eq_false_iff.mpr enabled]

theorem cross_edge (d : Graph) (v : Vertex) (u : Use Vertex) (r : _root_.DLDS.Flow.Routes.Route) :
    cross u r = if DLDS.Flow.SingleIntroductionReference.Guarded.guard d r.1 (u.edge id v) then
      consume (u.edge id v) r.2 else none := by
  unfold cross DLDS.Flow.SingleIntroductionReference.Guarded.guard DLDS.Flow.SingleIntroductionReference.Guarded.compressorOverlay DLDS.Flow.LambdaFlow.labelGuard
  simp only [DLDS.Flow.SingleIntroductionReference.Guarded.compressorLabel,Use.edge]
  cases h : u.label.isEmpty <;> simp [h,DLDS.Flow.LambdaFlow.labelAgreesB,consume]

theorem unary_meaning (d : Graph) (v : Vertex) (a : Formula) (u : Use Vertex)
    (seeds : List (Seed Vertex)) (r : _root_.DLDS.Flow.Routes.Route) :
    ((unaryRoute d (u.edge id v) a none true r).toList.flatMap fun out =>
      (continuations (u.colour == 0) out.2 seeds).map fun w => (out.1,w)) =
    (match cross u r with
     | none => []
     | some tail => (continuations (u.colour == 0) tail seeds).map fun w => (depRemove r.1 a,w)) := by
  rw [cross_edge d v u r]
  unfold unaryRoute
  simp only [Bool.and_true]
  by_cases guarded : DLDS.Flow.SingleIntroductionReference.Guarded.guard d r.1 (u.edge id v) = true
  · simp only [guarded,ite_true]
    cases consume (u.edge id v) r.2 <;> simp_all
  · simp_all

theorem binary_meaning (d : Graph) (v : Vertex) (major minor : Use Vertex)
    (seeds : List (Seed Vertex)) (rm rn : _root_.DLDS.Flow.Routes.Route) :
    ((binaryRoute d (minor.edge id v) (major.edge id v) none rn rm).toList.flatMap fun out =>
      (continuations (major.colour == 0 && minor.colour == 0) out.2 seeds).map fun w => (out.1,w)) =
    (match cross major rm, cross minor rn with
    | some left, some right => if left == right then
        (continuations (major.colour == 0 && minor.colour == 0) left seeds).map fun w => (mergeDependencies rn.1 rm.1,w)
      else []
    | _, _ => []) := by
  rw [cross_edge d v major rm, cross_edge d v minor rn]
  unfold binaryRoute
  cases cm : consume (major.edge id v) rm.2 <;>
    cases cn : consume (minor.edge id v) rn.2 <;>
    by_cases hm : DLDS.Flow.SingleIntroductionReference.Guarded.guard d rm.1 (major.edge id v) = true <;>
    by_cases hn : DLDS.Flow.SingleIntroductionReference.Guarded.guard d rn.1 (minor.edge id v) = true <;>
    simp_all
  rename_i left right
  by_cases same : left = right
  · subst right; simp
  · simp [same, Ne.symm same]
end DLDS.Search.Circuit.Permitted
