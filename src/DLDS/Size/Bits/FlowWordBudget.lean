import DLDS.Flow.Routes.ProductionRows

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.ProductionRows

def WordFrame (productionList : ProductionEntries) : Prop :=
  ∀ v q, (v,q) ∈ productionList → ∀ seed ∈ q.seeds, seed.word.length ≤ v.LEVEL

theorem cross_budget (u : Use Vertex) (r : _root_.DLDS.Flow.Routes.Route) (tail : ColourPath) (level : Nat)
    (input : r.2.length ≤ u.port.LEVEL) (edgeLevel : u.port.LEVEL = level + 1)
    (crossed : cross u r = some tail) : tail.length ≤ level := by
  unfold cross at crossed
  split at crossed
  · cases word : r.2 with
    | nil =>
        simp only [word,consume] at crossed
        split at crossed
        · cases Option.some.inj crossed; simp
        · contradiction
    | cons c rest =>
        simp only [word,consume] at crossed
        split at crossed
        · cases Option.some.inj crossed
          simp only [word,List.length_cons] at input
          omega
        · contradiction
  · contradiction

theorem continuation_budget (zero : Bool) (tail : ColourPath) (seeds : List (Seed Vertex))
    (level : Nat) (ht : tail.length ≤ level) (hs : ∀ seed ∈ seeds, seed.word.length ≤ level)
    (word : ColourPath) (member : word ∈ continuations zero tail seeds) : word.length ≤ level := by
  simp only [continuations,List.mem_cons] at member
  rcases member with rfl | member
  · exact ht
  · split at member
    · obtain ⟨seed,hseed,rfl⟩ := List.mem_map.mp member
      exact hs seed hseed
    · contradiction

theorem step_word_budget (productionList : ProductionEntries) (d : Graph) (levels : _root_.DLDS.Flow.UnitLevels d)
    (frame : WordFrame productionList) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (bounded : ∀ v r, r ∈ prior v → r.2.length ≤ v.LEVEL)
    (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) (produced : r ∈ step productionList d prior v) : r.2.length ≤ v.LEVEL := by
  simp only [step,List.mem_eraseDups,List.mem_flatMap] at produced
  obtain ⟨⟨target,q⟩,listed,h⟩ := produced
  split at h
  · rename_i same
    have eq : target = v := by simpa using same
    subst target
    unfold contribution at h
    split at h
    · rename_i permitted
      have inputLevels : ∀ u ∈ q.inputs, u.port.LEVEL = v.LEVEL + 1 := by
        intro u hu
        have parts : (typedB v q = true ∧
            (q.inputs.all fun u => decide (u.edge id v ∈ Graph.neighborhood.incoming v d)) = true) ∧
            (q.seeds.all (seedBoundB d v)) = true := by
          simpa only [authorizedB,Bool.and_eq_true] using permitted
        have edges := parts.1.2
        have edgeMember := of_decide_eq_true (List.all_eq_true.mp edges u hu)
        have whole : u.edge id v ∈ d.EDGES := mem_incoming_mem_edges v d edgeMember
        exact levels _ whole
      have seedLevels := frame v q listed
      unfold DLDS.Flow.ProductionFlow.step at h
      cases q with
      | hyp seeds =>
          obtain ⟨seed,hs,rfl⟩ := List.mem_map.mp h
          exact seedLevels seed hs
      | intro a u seeds =>
          obtain ⟨input,hi,h⟩ := List.mem_flatMap.mp h
          cases crossing : cross u input with
          | none => simp [spec,crossing] at h
          | some tail =>
              simp only [spec,crossing,List.mem_map] at h
              obtain ⟨word,hw,rfl⟩ := h
              exact continuation_budget _ _ _ _
                (cross_budget u input tail _ (bounded u.port input hi)
                  (inputLevels u (by simp [Rule.inputs])) crossing) seedLevels word hw
      | elim m n seeds =>
          obtain ⟨rm,hm,h⟩ := List.mem_flatMap.mp h
          obtain ⟨rn,hn,h⟩ := List.mem_flatMap.mp h
          cases left : cross m rm <;> cases right : cross n rn <;> simp only [spec,left,right] at h
          all_goals try contradiction
          split at h
          · obtain ⟨word,hw,rfl⟩ := List.mem_map.mp h
            exact continuation_budget _ _ _ _
              (cross_budget m rm _ _ (bounded m.port rm hm)
                (inputLevels m (by simp [Rule.inputs])) left) seedLevels word hw
          · contradiction
    · contradiction
  · contradiction

theorem evaluate_word_budget (productionList : ProductionEntries) (d : Graph) (levels : _root_.DLDS.Flow.UnitLevels d)
    (frame : WordFrame productionList) : ∀ fuel v r, r ∈ evaluate productionList d fuel v → r.2.length ≤ v.LEVEL := by
  intro fuel
  induction fuel with
  | zero => intro v r h; cases h
  | succ n ih => exact step_word_budget productionList d levels frame _ ih

theorem level_zero_exhausts (productionList : ProductionEntries) (d : Graph) (levels : _root_.DLDS.Flow.UnitLevels d)
    (frame : WordFrame productionList) (v : Vertex) (zero : v.LEVEL = 0) (fuel : Nat) (r : _root_.DLDS.Flow.Routes.Route)
    (member : r ∈ evaluate productionList d fuel v) : r.2 = [] := by
  have bound := evaluate_word_budget productionList d levels frame fuel v r member
  exact List.length_eq_zero_iff.mp (by omega)

end DLDS.Flow.ProductionRows
