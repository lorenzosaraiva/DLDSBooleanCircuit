import DLDS.Flow.Routes.Route.Algebra

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.FlowBranchingGridBridge
namespace DLDS.Flow.SeedFirstProduction

def words (originalEmpty zeroInputs : Bool) (tail : ColourPath) (seeds : List (Seed Vertex)) : List ColourPath :=
  if originalEmpty && zeroInputs && tail.isEmpty && !seeds.isEmpty then seeds.map Seed.word
  else continuations zeroInputs tail seeds


@[simp] theorem words_nil (e z : Bool) (t : ColourPath) : words e z t [] = [t] := by
  simp [words,continuations]

theorem words_subset (e z : Bool) (t : ColourPath) (ss : List (Seed Vertex)) :
    words e z t ss ⊆ continuations z t ss := by
  intro w hw
  unfold words at hw
  split at hw
  · rename_i h
    simp only [Bool.and_eq_true] at h
    simp only [continuations,h.1.1.2,h.1.2,Bool.true_and,if_true]
    exact List.mem_cons_of_mem _ hw
  · exact hw

def production (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex) : DLDS.Flow.ProductionRows.Production → List _root_.DLDS.Flow.Routes.Route
  | .hyp seeds => seeds.map fun seed => (_root_.DLDS.Flow.normalizeDep [v.FORMULA],seed.word)
  | .intro a u seeds => (prior u.port).flatMap fun r =>
      match cross u r with
      | none => []
      | some tail => (words r.2.isEmpty (u.colour == 0) tail seeds).map
          fun word => (depRemove r.1 a,word)
  | .elim major minor seeds => (prior major.port).flatMap fun rm =>
      (prior minor.port).flatMap fun rn =>
      match cross major rm, cross minor rn with
      | some left, some right =>
          if left == right then
            (words (rm.2.isEmpty && rn.2.isEmpty) (major.colour == 0 && minor.colour == 0) left seeds).map
              fun word => (mergeDependencies rn.1 rm.1,word)
          else []
      | _, _ => []

theorem production_subset (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex) (p : DLDS.Flow.ProductionRows.Production) :
    production prior v p ⊆ DLDS.Flow.ProductionFlow.step (DLDS.Flow.ProductionRows.spec p) prior v := by
  intro r hr
  cases p with
  | hyp ss => exact hr
  | intro a u ss =>
    simp only [production,List.mem_flatMap] at hr
    obtain ⟨input,hi,hr⟩ := hr
    simp only [DLDS.Flow.ProductionFlow.step,DLDS.Flow.ProductionRows.spec,List.mem_flatMap]
    refine ⟨input,hi,?_⟩
    cases hc : cross u input with
    | none => simp [hc] at hr
    | some tail =>
      simp only [hc,List.mem_map] at hr ⊢
      obtain ⟨w,hw,eq⟩ := hr
      exact ⟨w,words_subset _ _ _ _ hw,eq⟩
  | elim major minor ss =>
    simp only [production,List.mem_flatMap] at hr
    obtain ⟨rm,hm,rn,hn,hr⟩ := hr
    simp only [DLDS.Flow.ProductionFlow.step,DLDS.Flow.ProductionRows.spec,List.mem_flatMap]
    refine ⟨rm,hm,rn,hn,?_⟩
    cases hl : cross major rm <;> cases hs : cross minor rn <;> simp only [hl,hs] at hr ⊢
    all_goals try contradiction
    split at hr
    · rename_i same
      simp only [same,if_true,List.mem_map] at hr ⊢
      obtain ⟨w,hw,eq⟩ := hr
      exact ⟨w,words_subset _ _ _ _ hw,eq⟩
    · contradiction

def contribution (d : Graph) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex) (p : DLDS.Flow.ProductionRows.Production) :=
  if DLDS.Flow.ProductionRows.authorizedB d v p then production prior v p else []

def step (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex) :=
  (productionList.flatMap fun (atVertex,p) => if atVertex == v then contribution d prior v p else []).eraseDups

theorem contribution_subset (d : Graph) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex) (p : DLDS.Flow.ProductionRows.Production) :
    contribution d prior v p ⊆ DLDS.Flow.ProductionRows.contribution d prior v p := by
  unfold contribution DLDS.Flow.ProductionRows.contribution
  split
  · exact production_subset prior v p
  · exact List.Subset.refl _

theorem step_subset (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex) :
    step productionList d prior v ⊆ DLDS.Flow.ProductionRows.step productionList d prior v := by
  intro r hr
  simp only [step,List.mem_eraseDups,List.mem_flatMap] at hr
  obtain ⟨e,he,hr⟩ := hr
  simp only [DLDS.Flow.ProductionRows.step,List.mem_eraseDups,List.mem_flatMap]
  refine ⟨e,he,?_⟩
  split at hr
  · rename_i h
    simp only [h,if_true]
    exact contribution_subset _ _ _ _ hr
  · contradiction

theorem contribution_congr (d : Graph) (v : Vertex) (p : DLDS.Flow.ProductionRows.Production)
    (left right : Vertex → List _root_.DLDS.Flow.Routes.Route) (agree : ∀ u ∈ predsOf d v, left u = right u) :
    contribution d left v p = contribution d right v p := by
  unfold contribution
  split
  · rename_i permission
    have inputs : ∀ u ∈ p.inputs, left u.port = right u.port := by
      intro u hu
      have h := permission
      simp only [DLDS.Flow.ProductionRows.authorizedB,Bool.and_eq_true] at h
      exact agree u.port (DLDS.Flow.OnGraph.incoming_start_pred d v _
        (of_decide_eq_true (List.all_eq_true.mp h.1.2 u hu)))
    cases p with
    | hyp ss => rfl
    | intro a u ss => simp only [production,inputs u (by simp [Rule.inputs])]
    | elim m n ss => simp only [production,inputs m (by simp [Rule.inputs]),inputs n (by simp [Rule.inputs])]
  · rfl

theorem step_congr (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (v : Vertex)
    (left right : Vertex → List _root_.DLDS.Flow.Routes.Route) (agree : ∀ u ∈ predsOf d v, left u = right u) :
    step productionList d left v = step productionList d right v := by
  unfold step
  congr 1
  apply List.flatMap_congr
  rintro ⟨w,p⟩ _
  dsimp only
  split
  · exact contribution_congr d v p left right agree
  · rfl

def kernel (productionList : DLDS.Flow.ProductionRows.ProductionEntries) : _root_.DLDS.Flow.Kernel := ⟨step productionList,step_congr productionList⟩
abbrev evaluate (productionList : DLDS.Flow.ProductionRows.ProductionEntries) := DLDS.Flow.Kernel.evaluateAt (kernel productionList)

theorem evaluate_subset (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) : ∀ fuel v,
    evaluate productionList d fuel v ⊆ DLDS.Flow.ProductionRows.evaluate productionList d fuel v := by
  intro fuel
  induction fuel with
  | zero => intro v; exact List.Subset.refl _
  | succ fuel ih =>
    intro v
    exact (step_subset productionList d _ v).trans (DLDS.Flow.ProductionRows.step_mono productionList d _ _ ih v)


end DLDS.Flow.SeedFirstProduction
