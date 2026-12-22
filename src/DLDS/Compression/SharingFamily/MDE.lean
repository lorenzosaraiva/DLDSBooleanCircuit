import DLDS.Compression.Driver.Family
import DLDS.Flow.MixedDomain.Local

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
namespace DLDS.Compression.SharingFamily

abbrev mdeLoc (u v : Vertex) := DLDS.Compression.MixedEliminationContraction.replaceEndpoint u v (DLDS.Compression.MixedEliminationContraction.replacement u v)

theorem mde_formula (u v : Vertex) (same : u.FORMULA=v.FORMULA) (x : Vertex) :
    (mdeLoc u v x).FORMULA=x.FORMULA := by
  by_cases a : x=u <;> by_cases b : x=v <;>
    simp_all [mdeLoc,DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.MixedEliminationContraction.replacement]

theorem mde_hypothesis (u v x : Vertex) (hyp : x.HYPOTHESIS=true) :
    (mdeLoc u v x).HYPOTHESIS=true := by
  simp only [mdeLoc,DLDS.Compression.MixedEliminationContraction.replaceEndpoint]
  split
  · rfl
  · exact hyp


theorem mde_retained_record (s : State) (u v : Vertex) (moved : Graph)
    (a : Ancestral) (member : a∈s.graph.PATHS) :
    path (mdeLoc u v a.START) (mdeLoc u v a.END) a.COLOURS ∈
      (mdeState s u v moved).graph.PATHS := by
  simp only [mdeState,List.mem_eraseDups,List.mem_append,List.mem_map]
  exact Or.inr ⟨a,member,rfl⟩

theorem mde_address (s : State) (u v : Vertex) (moved : Graph)
    (x start : Vertex) (word : ColourPath)
    (bound : seedBoundB s.graph x (.addressed start word)=true) :
    Seed.addressed (mdeLoc u v start) word∈addresses (mdeState s u v moved).graph (mdeLoc u v x) := by
  have member : path start x word∈s.graph.PATHS := by
    simpa only [seedBoundB,List.contains_iff_mem] using bound
  have kept := mde_retained_record s u v moved (path start x word) member
  apply List.mem_map.mpr
  refine ⟨path (mdeLoc u v start) (mdeLoc u v x) word,?_,rfl⟩
  exact List.mem_filter.mpr ⟨kept,by simp⟩

theorem mde_source_contribution (s : State) (u v : Vertex) (moved : Graph)
    (same : u.FORMULA=v.FORMULA) (x : Vertex) (ss : List (Seed Vertex))
    (selected : Selected s.productionList s.graph x (.hyp ss))
    (seed : Seed Vertex) (member : seed∈ss) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) :
    (_root_.DLDS.Flow.normalizeDep [x.FORMULA],seed.word) ∈ DLDS.Flow.SeedFirstProduction.step
      (mdeState s u v moved).productionList (mdeState s u v moved).graph prior (mdeLoc u v x) := by
  let next := mdeState s u v moved
  let seeds := .plain::addresses next.graph (mdeLoc u v x)
  have auth := selected.2
  simp only [authorizedB,typedB,Rule.inputs,Rule.seeds,List.all_nil,Bool.and_true,
    Bool.and_eq_true] at auth
  have entry : (mdeLoc u v x,Rule.hyp seeds)∈next.productionList := by
    apply List.mem_map.mpr
    exact ⟨(x,.hyp ss),selected.1,rfl⟩
  have bounds : seeds.all (seedBoundB next.graph (mdeLoc u v x))=true := by
    simp only [seeds,List.all_cons,seedBoundB,Bool.true_and]
    exact List.all_eq_true.mpr (fun a ha => addresses_bound _ _ a ha)
  have permit : authorizedB next.graph (mdeLoc u v x) (.hyp seeds)=true := by
    simp [authorizedB,typedB,Rule.inputs,Rule.seeds,bounds,mde_hypothesis u v x auth.1]
  have word : ∃ a∈seeds, a.word=seed.word := by
    cases seed with
    | plain => exact ⟨.plain,by simp [seeds],rfl⟩
    | addressed start word =>
        refine ⟨.addressed (mdeLoc u v start) word,?_,rfl⟩
        exact List.mem_cons_of_mem _ (mde_address s u v moved x start word
          (List.all_eq_true.mp auth.2 _ member))
  obtain ⟨a,ha,hw⟩ := word
  have h := DLDS.Flow.hyp_member (prior := prior) ⟨entry,permit⟩ ha
  simpa only [mde_formula u v same,hw] using h

end DLDS.Compression.SharingFamily
