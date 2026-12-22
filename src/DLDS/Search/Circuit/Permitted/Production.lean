import DLDS.Flow.Routes.ProductionRows
import DLDS.Search.Circuit.Permitted.Operations
import DLDS.Search.Circuit.Production.Plan

 

open DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Search.Circuit.Permitted
set_option maxHeartbeats 20000000

def ruleRouteSlots {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (inputs : Vertex → List (RouteSlot n (1 + (F + I)))) (v : Vertex) :
    DLDS.Flow.ProductionRows.Production → List (RouteSlot n (1 + (F + I)))
  | .hyp seeds => seeds.map fun seed => constantRouteSlot basis (graphWords d) (_root_.DLDS.Flow.normalizeDep [v.FORMULA],seed.word)
  | .intro a u seeds => (inputs u.port).flatMap fun e =>
      continueRouteSlots basis d (u.colour == 0) seeds (unaryRouteSlot basis d (u.edge id v) a none true e)
  | .elim major minor seeds => (inputs major.port).flatMap fun em =>
      (inputs minor.port).flatMap fun en =>
        continueRouteSlots basis d (major.colour == 0 && minor.colour == 0) seeds
          (binaryRouteSlot basis d (minor.edge id v) (major.edge id v) none en em)

def rawRouteSlots {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (inputs : Vertex → List (RouteSlot n (1 + (F + I)))) (v : Vertex) :=
  productionList.flatMap fun entry => if entry.1 == v && DLDS.Flow.ProductionRows.authorizedB d v entry.2 then
    ruleRouteSlots basis d inputs v entry.2 else []

theorem permitted_seeds (d : Graph) (v : Vertex) (rule : DLDS.Flow.ProductionRows.Production)
    (permitted : DLDS.Flow.ProductionRows.authorizedB d v rule = true) :
    ∀ seed ∈ rule.seeds, seed.word ∈ [] :: graphWords d := by
  simp only [DLDS.Flow.ProductionRows.authorizedB,Bool.and_eq_true] at permitted
  have guards := permitted.2
  intro seed member
  have bound := List.all_eq_true.mp guards seed member
  cases seed with
  | plain => simp [Seed.word]
  | addressed start word =>
    have present : path start v word ∈ d.PATHS := by simpa [DLDS.Flow.ProductionRows.seedBoundB] using bound
    exact DLDS.Flow.FlowSize.residual_member d _ (DLDS.Flow.FlowSize.ancestral_allowed d _ present)

theorem rule_correct {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (inputs : Vertex → List (RouteSlot n (1 + (F + I)))) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (v : Vertex) (rule : DLDS.Flow.ProductionRows.Production) (state : Bits)
    (capacity : ([] :: graphWords d).length ≤ 2 ^ I)
    (supported : ∃ i, basis i = v.FORMULA)
    (seeds : ∀ seed ∈ rule.seeds, seed.word ∈ [] :: graphWords d)
    (inputCorrect : ∀ u, Encodes basis (graphWords d) state (inputs u) (prior u)) :
    Encodes basis (graphWords d) state (ruleRouteSlots basis d inputs v rule)
      (DLDS.Flow.ProductionFlow.step (DLDS.Flow.ProductionRows.spec rule) prior v) := by
  have continued := fun zero ss (sf : ∀ s ∈ ss, Seed.word s ∈ [] :: graphWords d)
      (es : List (RouteSlot n (1 + (F + I)))) rs (h : Encodes basis (graphWords d) state es rs) =>
    h.bind (continueRouteSlots basis d zero ss)
      (fun r => (continuations zero r.2 ss).map fun w => (r.1,w))
      (fun e inactive => continue_inactive basis d zero ss e state inactive)
      (fun e r live fit payload => continue_correct basis d zero ss e r state live fit payload capacity sf)
  cases rule with
  | hyp ss =>
      change Encodes _ _ _ (ss.map _) (ss.map _)
      have h := constants_encode (n := n) (I := I) basis (graphWords d)
        (ss.map fun seed => (_root_.DLDS.Flow.normalizeDep [v.FORMULA],seed.word)) state ?_
      · simpa only [List.map_map,Function.comp_def,ruleRouteSlots] using h
      intro r member
      obtain ⟨seed,hs,rfl⟩ := List.mem_map.mp member
      refine ⟨normalizeDep_canonical _,?_,seeds seed hs⟩
      intro f hf
      have same : f = v.FORMULA := by simpa using hf
      simpa [same] using supported
  | intro a u ss =>
      apply (inputCorrect u.port).bind
      · intro e inactive
        simpa using continued (u.colour == 0) ss seeds _ _
          (unaryRouteSlot_inactive basis d (u.edge id v) a none true e state inactive)
      · intro e r live fit payload
        have h := continued (u.colour == 0) ss seeds _ _
          (unaryRouteSlot_correct basis d (u.edge id v) a none true e r state live fit payload capacity (by simp))
        simpa only [List.flatMap_cons,List.flatMap_nil,List.append_nil,unary_meaning] using h
  | elim major minor ss =>
      apply (inputCorrect major.port).bind
      · intro em inactive
        have h := Encodes.classical_bind (basis := basis) (words := graphWords d) (state := state) (inputs minor.port) (fun en =>
          continueRouteSlots basis d (major.colour == 0 && minor.colour == 0) ss
            (binaryRouteSlot basis d (minor.edge id v) (major.edge id v) none en em)) (fun _ => []) (fun en _ => ?_)
        · simpa only [flatMap_empty] using h
        simpa [binaryEmission,seedModes] using continued _ ss seeds _ _
          (binaryEmission_inactive basis d [minor.edge id v] [major.edge id v] none en em state (Or.inr inactive))
      · intro em rm lm fm pm
        apply (inputCorrect minor.port).bind
        · intro en inactive
          simpa [binaryEmission,seedModes] using continued _ ss seeds _ _
            (binaryEmission_inactive basis d [minor.edge id v] [major.edge id v] none en em state (Or.inl inactive))
        · intro en rn ln fn pn
          have h := continued (major.colour == 0 && minor.colour == 0) ss seeds _ _
            (binaryRouteSlot_correct basis d (minor.edge id v) (major.edge id v) none en em rn rm state
              ln lm fn fm pn pm capacity (by simp))
          simpa only [List.flatMap_cons,List.flatMap_nil,List.append_nil,binary_meaning] using h

theorem raw_correct {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (inputs : Vertex → List (RouteSlot n (1 + (F + I))))
    (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex) (state : Bits)
    (capacity : ([] :: graphWords d).length ≤ 2 ^ I) (supported : ∃ i, basis i = v.FORMULA)
    (inputCorrect : ∀ u, Encodes basis (graphWords d) state (inputs u) (prior u)) :
    Encodes basis (graphWords d) state (rawRouteSlots basis d productionList inputs v)
      (productionList.flatMap fun entry => if entry.1 == v then DLDS.Flow.ProductionRows.contribution d prior v entry.2 else []) := by
  apply Encodes.classical_bind
  intro entry _
  by_cases atVertex : (entry.1 == v) = true <;>
    by_cases permitted : DLDS.Flow.ProductionRows.authorizedB d v entry.2 = true
  · simp only [atVertex,permitted,Bool.true_and,ite_true,DLDS.Flow.ProductionRows.contribution]
    exact rule_correct basis d inputs prior v entry.2 state capacity supported
      (permitted_seeds d v entry.2 permitted) inputCorrect
  all_goals simp [atVertex,permitted,DLDS.Flow.ProductionRows.contribution]; exact .nil

end DLDS.Search.Circuit.Permitted
