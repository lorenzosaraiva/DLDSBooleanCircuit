import DLDS.Search.SelectorProduction

 

namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Permitted DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows

private def ActivePrefix {α} (xs : List (Bool × α)) :=
  ∃ (a b : List α), xs = a.map (Prod.mk true) ++ b.map (Prod.mk false)

private theorem homogeneous {α β} (xs : List α) (z : Bool) (f : α → β) :
    ActivePrefix (xs.map fun x => (z,f x)) := by
  cases z
  · exact ⟨[],xs.map f,by simp [List.map_map,Function.comp_def]⟩
  · exact ⟨xs.map f,[],by simp [List.map_map,Function.comp_def]⟩

private theorem continued_prefix {n F I} (basis : Fin F → Formula) (d : Graph) (z : Bool) (ss)
    (e : RouteSlot n (1+(F+I))) (s : DLDS.Search.Circuit.Bits) :
    ActivePrefix ((continueRouteSlots basis d z ss e).map fun a => a.value s) := by
  let tail := fun seed => ((resumeRouteSlot basis d z seed e).value s).2
  let test := (fieldEqual (routeSlotResidual e) (fun _ => .constant false)).value s
  have shaped : ((continueRouteSlots basis d z ss e).map fun a => a.value s) =
      (e.live.value s,(e.value s).2) :: ss.map (fun seed => (e.live.value s && z && test,tail seed)) := by
    simp only [continueRouteSlots,List.map_cons,List.map_map]
    rfl
  rw [shaped]; cases hl : e.live.value s
  · exact ⟨[],(e.value s).2 :: ss.map tail,by simp [List.map_map,Function.comp_def]⟩
  · cases hz : z && test
    · exact ⟨[(e.value s).2],ss.map tail,by simp [hz,List.map_map,Function.comp_def]⟩
    · exact ⟨(e.value s).2 :: ss.map tail,[],by simp [hz,List.map_map,Function.comp_def]⟩

private theorem short_cases {α} (xs : List α) (h : xs.length ≤ 1) : xs=[] ∨ ∃ a, xs=[a] := by
  cases xs with
  | nil => simp
  | cons x xs => cases xs <;> simp_all

private theorem rule_prefix {n F I} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (short : ∀ u, (inputs u).length ≤ 1) (s : DLDS.Search.Circuit.Bits) :
    ActivePrefix ((ruleRouteSlots basis d inputs v p).map fun e => e.value s) := by
  have empty {α} : ActivePrefix ([] : List (Bool × α)) := ⟨[],[],rfl⟩
  cases p with
  | hyp ss =>
    simp only [ruleRouteSlots,List.map_map]
    exact homogeneous ss true _
  | intro a u ss =>
    obtain he|⟨e,he⟩ := short_cases _ (short u.port)
    · simpa [ruleRouteSlots,he] using empty
    · simpa [ruleRouteSlots,he] using continued_prefix basis d (u.colour==0) ss
        (unaryRouteSlot basis d (u.edge id v) a none true e) s
  | elim a b ss =>
    obtain ha|⟨x,ha⟩ := short_cases _ (short a.port)
    · simpa [ruleRouteSlots,ha] using empty
    obtain hb|⟨y,hb⟩ := short_cases _ (short b.port)
    · simpa [ruleRouteSlots,ha,hb] using empty
    · simpa [ruleRouteSlots,ha,hb] using continued_prefix basis d (a.colour==0 && b.colour==0) ss
        (binaryRouteSlot basis d (b.edge id v) (a.edge id v) none y x) s

/-- With at most one input at each port, live slots precede all inactive slots. The live rank is their physical index. -/
theorem rule_live_index {n F I} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (short : ∀ u, (inputs u).length ≤ 1) (s : DLDS.Search.Circuit.Bits) (j : Nat) :
    let xs := (ruleRouteSlots basis d inputs v p).map fun e => e.value s
    (selected xs)[j]? = xs[j]?.bind (fun x => if x.1 then some x.2 else none) := by
  dsimp only
  obtain ⟨a,b,h⟩ := rule_prefix basis d v p inputs short s
  rw [h]
  have sel : selected (a.map (Prod.mk true) ++ b.map (Prod.mk false)) = a := by simp [selected,List.filterMap_map,Function.comp_def]
  rw [sel,List.getElem?_append]
  by_cases hj : j < a.length
  · simp [hj,List.getElem?_eq_getElem hj]
  · simp [hj,List.getElem?_eq_none (Nat.le_of_not_gt hj),List.getElem?_map,Option.bind_map,Function.comp_def]
end DLDS.Search.ReadingOracle
