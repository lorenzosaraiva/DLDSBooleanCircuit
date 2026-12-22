import DLDS.Compression.DistinctUses.ColourPreservation
import DLDS.Flow.QuotientGraphs.NHQuotientContexts

 

open DLDS.Flow.Semantic DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Size.LabelContext

def Origin (t : DLDS.NaturalDeduction.Tree) (level : Nat) (formula : Formula) (label : List Formula) : Prop :=
  label = [] ∨ ∃ p : Ports t, (placement t 0 1 p).LEVEL = level ∧
    (placement t 0 1 p).FORMULA = formula ∧ DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.context t p = label

def Supported (t : DLDS.NaturalDeduction.Tree) (d : Graph) : Prop :=
  ∀ e ∈ d.EDGES, Origin t e.START.LEVEL e.START.FORMULA e.DEPENDENCY

theorem initial_supported (t : DLDS.NaturalDeduction.Tree) : Supported t (DLDS.Compression.initial t).graph := by
  intro e he
  obtain ⟨p,h,l⟩ := DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.original_label t e he
  exact Or.inr ⟨p,congrArg Vertex.LEVEL h,congrArg Vertex.FORMULA h,l⟩

def Boundary (d : Graph) (x : Vertex) (e : Deduction) : Prop :=
  ∃ prior ∈ d.EDGES, prior.START = x ∧ prior.DEPENDENCY = e.DEPENDENCY

def Prepared (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) : Prop :=
  (∀ e ∈ p.leftOutgoing, Boundary d u e) ∧ Boundary d v p.rightOutgoing

theorem deduction_prepared {d u v p} (h : DLDS.Compression.Contraction.plan d u v = .ok p) :
    Prepared d u v p := by
  have b := DLDS.Flow.Fusion.matched_boundary d u v p h
  have source {x e} (he : e ∈ _root_.DLDS.Compression.MixedEliminationContraction.outgoing d x) : Boundary d x e := by
    have m := List.mem_filter.mp he
    exact ⟨e,m.1,by simpa using m.2,rfl⟩
  exact ⟨fun e he => source (b.outgoingLeft ▸ he),source (by rw [b.outgoingRight]; simp)⟩

theorem empty_prepared {d u v p} (h : DLDS.Compression.EmptyRoute.plan d u v = .ok p) : Prepared d u v p := by
  cases hp : DLDS.Compression.Contraction.plan (DLDS.Compression.EmptyRoute.mark d) u v with
  | error msg => simp [DLDS.Compression.EmptyRoute.plan,hp,Except.map] at h
  | ok q =>
    simp only [DLDS.Compression.EmptyRoute.plan,hp,Except.map,Except.ok.injEq] at h
    subst p
    have b := DLDS.Flow.Fusion.matched_boundary _ _ _ _ hp
    have pull {x e} (he : e ∈ _root_.DLDS.Compression.MixedEliminationContraction.outgoing (DLDS.Compression.EmptyRoute.mark d) x) :
        Boundary d x (DLDS.Compression.EmptyRoute.unmark d e) := by
      obtain ⟨mem,src⟩ := List.mem_filter.mp he
      obtain ⟨f,hf,rfl⟩ := List.mem_map.mp mem
      have eqs : (DLDS.Compression.EmptyRoute.markEdge d f).START = f.START := by
        unfold DLDS.Compression.EmptyRoute.markEdge; split <;> rfl
      rw [DLDS.Compression.EmptyRoute.unmark_mark d f hf]
      exact ⟨f,hf,by simpa only [eqs,beq_iff_eq] using src,rfl⟩
    refine ⟨?_,pull (by rw [b.outgoingRight]; simp)⟩
    intro e he
    obtain ⟨f,hf,rfl⟩ := List.mem_map.mp he
    exact pull (b.outgoingLeft ▸ hf)

theorem distinct_prepared_using (matcher : Graph → Vertex → Vertex → Except String DLDS.Compression.Contraction.Plan)
    (ok : ∀ {d u v p}, matcher d u v = .ok p → Prepared d u v p)
    {d u v p} (h : DLDS.Compression.DistinctUses.distinctPlanUsing matcher d u v = .ok p) : Prepared d u v p := by
  unfold DLDS.Compression.DistinctUses.distinctPlanUsing at h
  split at h <;> try contradiction
  rename_i ro hout
  simp only [Bind.bind,Except.bind] at h
  split at h <;> try contradiction
  rename_i q hq
  split at h <;> try contradiction
  cases h
  obtain ⟨left,_⟩ := ok hq
  refine ⟨?_,?_⟩
  · intro e he
    obtain ⟨g,hg,gs,gl⟩ := left e he
    obtain ⟨f,hf,rfl⟩ := List.mem_map.mp hg
    by_cases eq : f == ro
    · exact ⟨f,hf,by simpa only [eq,ite_true] using gs,by simpa only [eq,ite_true] using gl⟩
    · exact ⟨f,hf,by simpa only [eq,ite_false] using gs,by simpa only [eq,ite_false] using gl⟩
  · have member : ro ∈ _root_.DLDS.Compression.MixedEliminationContraction.outgoing d v := by rw [hout]; simp
    obtain ⟨hm,hs⟩ := List.mem_filter.mp member
    exact ⟨ro,hm,by simpa using hs,rfl⟩

theorem distinct_prepared {d u v p} (h : DLDS.Compression.DistinctUses.distinctPlan d u v = .ok p) :
    Prepared d u v p := by
  unfold DLDS.Compression.DistinctUses.distinctPlan at h
  split at h
  · cases h; exact distinct_prepared_using _ (fun h => deduction_prepared h) (by assumption)
  · exact distinct_prepared_using _ (fun h => empty_prepared h) h

theorem deduction_supported {t s u v p} (src : Supported t s.graph)
    (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA) (b : Prepared s.graph u v p) :
    Supported t (DLDS.Compression.Ancestry.deduction s u v p).graph := by
  have fromBoundary {x e} (he : Boundary s.graph x e) : Origin t x.LEVEL x.FORMULA e.DEPENDENCY := by
    obtain ⟨prior,m,hs,hl⟩ := he
    rw [← hs,← hl]; exact src prior m
  intro e he
  obtain ⟨prior,hin,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp he)
  change Origin t (location u v prior.START).LEVEL (location u v prior.START).FORMULA prior.DEPENDENCY
  rw [DLDS.Compression.Fan.location_level _ _ lev,DLDS.Compression.Fusion.location_formula _ _ form]
  rcases List.mem_append.mp hin with keep | use
  · exact src prior (List.mem_filter.mp keep).1
  · split at use
    · simp only [List.mem_singleton] at use
      subst prior; exact Or.inl rfl
    · rcases List.mem_append.mp use with left | right
      · obtain ⟨f,hf,rfl⟩ := List.mem_map.mp left
        exact fromBoundary (x := u) (e := f) (b.1 f hf)
      · simp only [List.mem_singleton] at right
        subst prior
        change Origin t u.LEVEL u.FORMULA _
        rw [lev,form]; exact fromBoundary b.2

end DLDS.Size.LabelContext
