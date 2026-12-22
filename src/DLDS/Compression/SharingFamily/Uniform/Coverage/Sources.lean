import DLDS.Compression.SharingFamily.Uniform.Anchors
import DLDS.Flow.OccurrenceCover.OriginalSeparation
import DLDS.Size.Graph.SimpleFusion

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.AuthorizedColourWalk DLDS.Compression.HorizontalCompressionInput DLDS.Flow.GridCertificateSoundness
namespace DLDS.Compression.Ancestry.Uniform

def InputCovered (d : Graph) : Prop := ∀ x∈d.NODES,
  x.HYPOTHESIS=true ∨ ∃ e∈d.EDGES,e.END=x

def PureSources (d : Graph) : Prop := ∀ x∈d.NODES,pureHyp d x=true →
  (∀ e∈d.EDGES,e.START=x → e.COLOUR=0 ∧ e.DEPENDENCY=[x.FORMULA]) ∧
  (x.COLLAPSED=false → ∀ e∈d.EDGES,∀ g∈d.EDGES,e.START=x → g.START=x → e=g)

theorem pure_empty {d x} (pure : pureHyp d x=true) :
    x.HYPOTHESIS=true ∧ DLDS.Compression.MixedEliminationContraction.incoming d x=[] := by
  simpa only [pureHyp,Bool.and_eq_true,List.isEmpty_iff] using pure

theorem pure_of_empty {d x} (hyp : x.HYPOTHESIS=true) (empty : DLDS.Compression.MixedEliminationContraction.incoming d x=[]) :
    pureHyp d x=true := by simp [pureHyp,hyp,empty]

theorem input_covered_tree (t : DLDS.NaturalDeduction.Tree) (formed : t.wellFormedB=true) : InputCovered (ndTreeToGraph t) := by
  intro x hx
  by_cases hyp : x.HYPOTHESIS=true
  · exact Or.inl hyp
  · right
    by_contra none
    have empty : Graph.neighborhood.incoming x (ndTreeToGraph t)=[] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro e he
      exact none ⟨e,mem_incoming_mem_edges _ _ he,mem_incoming_end_eq _ _ he⟩
    have shaped := DLDS.Compression.AuthorizedOriginalSeparation.tree_rule t formed x hx
    simp [RuleShapeOK,ruleShapeOKB,classifyRule?,hyp,empty] at shaped

theorem pure_sources_tree (t : DLDS.NaturalDeduction.Tree) (formed : t.wellFormedB=true) : PureSources (ndTreeToGraph t) := by
  intro x hx pure
  constructor
  · intro e he start
    have colour := ndTreeToGraph_edges_colour_zero t e he
    have dependency := (encodeNDTreeAt_edges_rule_correct t 0 1 formed e he).2
    have hypothesis := (pure_empty pure).1
    rw [start] at dependency
    have label : e.DEPENDENCY=[x.FORMULA] := by
      simpa [outDep,classifyRule?,hypothesis,normalizeDep_singleton] using dependency
    exact ⟨colour,label⟩
  · intro _ e he g hg es gs
    exact DLDS.Flow.First.tree_outgoing_unique t e g he hg (es.trans gs.symm)

structure CollapseMap (d target : Graph) (u v fresh : Vertex)
    (f : Vertex → Vertex) (change : Deduction → Deduction) : Prop extends EdgeMap d target f change where
  point : ∀ x,f x=if x=u ∨ x=v then fresh else x
  nodes : ∀ x∈target.NODES,∃ prior∈d.NODES,f prior=x
  edges : ∀ e∈target.EDGES,∃ prior∈d.EDGES,change prior=e
  hyp : ∀ x,x.HYPOTHESIS=true → (f x).HYPOTHESIS=true
  formula : ∀ x,(f x).FORMULA=x.FORMULA
  collapsed : fresh.COLLAPSED=true
  ordinary : ∀ e,f e.START≠fresh → (change e).COLOUR=e.COLOUR ∧ (change e).DEPENDENCY=e.DEPENDENCY

theorem CollapseMap.left {d target u v fresh f change} (m : CollapseMap d target u v fresh f change) : f u=fresh := by simp [m.point]
theorem CollapseMap.right {d target u v fresh f change} (m : CollapseMap d target u v fresh f change) : f v=fresh := by simp [m.point]
theorem CollapseMap.fixed {d target u v fresh f change} (m : CollapseMap d target u v fresh f change)
    {x} (different : f x≠fresh) : f x=x := by
  rw [m.point] at different ⊢
  split at different
  · exact False.elim (different rfl)
  · simp_all

theorem CollapseMap.input_covered {d target u v fresh f change} (m : CollapseMap d target u v fresh f change)
    (before : InputCovered d) : InputCovered target := by
  intro x hx
  obtain ⟨prior,ho,rfl⟩ := m.nodes x hx
  rcases before prior ho with hyp|anchor
  · exact Or.inl (m.hyp prior hyp)
  · exact Or.inr (anchor_map m.toEdgeMap anchor)

theorem CollapseMap.empty_preimage {d target u v fresh f change} (m : CollapseMap d target u v fresh f change)
    {x} (empty : DLDS.Compression.MixedEliminationContraction.incoming target (f x)=[]) : DLDS.Compression.MixedEliminationContraction.incoming d x=[] := by
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro e he
  have prior := (List.mem_filter.mp he)
  have endEq : e.END=x := by simpa using prior.2
  have member : change e∈DLDS.Compression.MixedEliminationContraction.incoming target (f x) := by
    simp only [DLDS.Compression.MixedEliminationContraction.incoming,List.mem_filter]
    exact ⟨m.member e prior.1,by simp [m.finish,endEq]⟩
  simpa [empty] using member

theorem CollapseMap.fresh_not_pure {d target u v fresh f change} (m : CollapseMap d target u v fresh f change)
    (before : InputCovered d) (ul : u∈d.NODES) (vl : v∈d.NODES)
    (eligible : ¬ (pureHyp d u=true ∧ pureHyp d v=true)) : pureHyp target fresh≠true := by
  intro pure
  have empty := (pure_empty pure).2
  have make (x : Vertex) (listed : x∈d.NODES) (eq : f x=fresh) : pureHyp d x=true := by
    have priorEmpty := m.empty_preimage (x:=x) (by simpa [eq] using empty)
    have hypothesis : x.HYPOTHESIS=true := by
      rcases before x listed with hyp|⟨e,he,endEq⟩
      · exact hyp
      · have impossible : e∈DLDS.Compression.MixedEliminationContraction.incoming d x := by simp [DLDS.Compression.MixedEliminationContraction.incoming,he,endEq]
        simpa [priorEmpty] using impossible
    exact pure_of_empty hypothesis priorEmpty
  exact eligible ⟨make u ul m.left,make v vl m.right⟩

theorem CollapseMap.pure_preimage {d target u v fresh f change} (m : CollapseMap d target u v fresh f change)
    {x} (pure : pureHyp target (f x)=true) (different : f x≠fresh) : pureHyp d x=true := by
  have fixed := m.fixed different
  exact pure_of_empty (by simpa [fixed] using (pure_empty pure).1) (m.empty_preimage (pure_empty pure).2)

/-- Every pure source after a MUE collapse was an unselected pure source
before it. Its full outgoing uses retain their colours and static labels. -/
theorem CollapseMap.mue_sources {d target u v fresh f change} (m : CollapseMap d target u v fresh f change)
    (covered : InputCovered d) (sources : PureSources d) (attached : DLDS.Compression.SimpleFusion.Attached d)
    (ul : u∈d.NODES) (vl : v∈d.NODES)
    (eligible : ¬ (pureHyp d u=true ∧ pureHyp d v=true)) : PureSources target := by
  have notPure := m.fresh_not_pure covered ul vl eligible
  intro x hx pure
  have notFresh : x≠fresh := by intro eq; subst x; exact notPure pure
  obtain ⟨prior,ho,eq⟩ := m.nodes x hx
  have priorPure := m.pure_preimage (x:=prior) (by simpa [eq] using pure) (by simpa [eq] using notFresh)
  have fixed : prior=x := (m.fixed (by simpa [eq] using notFresh)).symm.trans eq
  subst prior
  have priorFacts := sources x ho priorPure
  have preimage (e : Deduction) (he : e∈target.EDGES) (start : e.START=x) :
      ∃ prior∈d.EDGES,change prior=e ∧ prior.START=x := by
    obtain ⟨prior,ho,rfl⟩ := m.edges e he
    have start' : f prior.START=x := by simpa only [m.start] using start
    exact ⟨prior,ho,rfl,(m.fixed (by simpa [start'] using notFresh)).symm.trans start'⟩
  constructor
  · intro e he start
    obtain ⟨prior,ho,rfl,source⟩ := preimage e he start
    have fields := m.ordinary prior (by simpa [source,eq] using notFresh)
    have original := priorFacts.1 prior ho source
    exact ⟨fields.1.trans original.1,fields.2.trans original.2⟩
  · intro freshFlag e he g hg es gs
    obtain ⟨prior,ho,rfl,source⟩ := preimage e he es
    obtain ⟨prior',ho',rfl,source'⟩ := preimage g hg gs
    rw [priorFacts.2 freshFlag prior ho prior' ho' source source']

/-- MDE changes no deduction colour or label. Its selected original sources
are explicitly pure; a fresh output source is never the collapsed replacement. -/
theorem CollapseMap.mde_sources {d target u v fresh f change} (m : CollapseMap d target u v fresh f change)
    (sources : PureSources d) (attached : DLDS.Compression.SimpleFusion.Attached d)
    (ul : u∈d.NODES) (vl : v∈d.NODES) (pu : pureHyp d u=true) (pv : pureHyp d v=true)
    (fields : ∀ e,(change e).COLOUR=e.COLOUR ∧ (change e).DEPENDENCY=e.DEPENDENCY) : PureSources target := by
  intro x hx pure
  constructor
  · intro e he start
    obtain ⟨prior,ho,rfl⟩ := m.edges e he
    have eq : f prior.START=x := by simpa only [m.start] using start
    have priorPure : pureHyp d prior.START=true := by
      by_cases left : prior.START=u
      · simpa [left] using pu
      by_cases right : prior.START=v
      · simpa [right] using pv
      have fixed : f prior.START=prior.START := by simp [m.point,left,right]
      exact pure_of_empty ((congrArg Vertex.HYPOTHESIS (fixed.symm.trans eq)).trans (pure_empty pure).1)
        (m.empty_preimage (x:=prior.START) (by simpa [eq] using (pure_empty pure).2))
    have original := (sources prior.START (attached prior ho).1 priorPure).1 prior ho rfl
    have formula : prior.START.FORMULA=x.FORMULA := (m.formula prior.START).symm.trans (congrArg Vertex.FORMULA eq)
    exact ⟨(fields prior).1.trans original.1,by rw [(fields prior).2,original.2,formula]⟩
  · intro freshFlag e he g hg es gs
    have notFresh : x≠fresh := by intro eq; rw [eq,m.collapsed] at freshFlag; contradiction
    obtain ⟨prior,ho,rfl⟩ := m.edges e he
    obtain ⟨prior',ho',rfl⟩ := m.edges g hg
    have eq : f prior.START=x := by simpa only [m.start] using es
    have eq' : f prior'.START=x := by simpa only [m.start] using gs
    have source : prior.START=x := (m.fixed (by simpa [eq] using notFresh)).symm.trans eq
    have source' : prior'.START=x := (m.fixed (by simpa [eq'] using notFresh)).symm.trans eq'
    have priorPure := m.pure_preimage (x:=prior.START) (by simpa [eq] using pure) (by simpa [eq] using notFresh)
    have equal := (sources prior.START (attached prior ho).1 priorPure).2 (by simpa [source] using freshFlag)
      prior ho prior' ho' rfl (source'.trans source.symm)
    rw [equal]

end DLDS.Compression.Ancestry.Uniform
