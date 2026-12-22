import DLDS.Flow.SeedFirst.Selection

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Certificate.Local
namespace DLDS.Flow
abbrev step := DLDS.Flow.SeedFirstProduction.step
abbrev kernel := DLDS.Flow.SeedFirstProduction.kernel
abbrev _root_.DLDS.Flow.evaluateSeedFirst := DLDS.Flow.SeedFirstProduction.evaluate
abbrev production := DLDS.Flow.SeedFirstProduction.production
abbrev Selected := DLDS.Flow.ProductionRows.Selected

theorem mem_step_iff (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph)
    (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) :
    r ∈ step productionList d prior v ↔ ∃ p, Selected productionList d v p ∧ r ∈ production prior v p := by
  simp only [step,DLDS.Flow.SeedFirstProduction.step,List.mem_eraseDups,List.mem_flatMap]
  constructor
  · rintro ⟨⟨place,p⟩,entry,member⟩
    split at member
    · rename_i same
      have eq : place=v := by simpa using same
      subst place
      unfold DLDS.Flow.SeedFirstProduction.contribution at member
      split at member
      · exact ⟨p,⟨entry,by assumption⟩,member⟩
      · contradiction
    · contradiction
  · rintro ⟨p,⟨entry,auth⟩,member⟩
    exact ⟨(v,p),entry,by simpa [DLDS.Flow.SeedFirstProduction.contribution,auth] using member⟩


theorem hyp_member (s : Selected productionList d v (.hyp ss)) (h : seed ∈ ss) :
    (_root_.DLDS.Flow.normalizeDep [v.FORMULA],seed.word) ∈ step productionList d prior v :=
  (mem_step_iff _ _ _ _ _).mpr ⟨_,s,List.mem_map.mpr ⟨seed,h,rfl⟩⟩


theorem prior_mono (productionList) (d) (a b : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (sub : ∀ u, a u ⊆ b u) (v) : step productionList d a v ⊆ step productionList d b v := by
  intro r member
  obtain ⟨p,s,h⟩ := (mem_step_iff _ _ _ _ _).mp member
  apply (mem_step_iff _ _ _ _ _).mpr
  refine ⟨p,s,?_⟩
  cases p with
  | hyp ss => exact h
  | intro x u ss =>
    obtain ⟨input,hi,hr⟩ := List.mem_flatMap.mp h
    exact List.mem_flatMap.mpr ⟨input,sub _ hi,hr⟩
  | elim m n ss =>
    obtain ⟨rm,hm,rest⟩ := List.mem_flatMap.mp h
    obtain ⟨rn,hn,hr⟩ := List.mem_flatMap.mp rest
    exact List.mem_flatMap.mpr ⟨rm,sub _ hm,List.mem_flatMap.mpr ⟨rn,sub _ hn,hr⟩⟩

end DLDS.Flow
