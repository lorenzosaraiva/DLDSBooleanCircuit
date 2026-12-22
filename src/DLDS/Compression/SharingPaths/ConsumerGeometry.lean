import DLDS.Compression.SharingFamily.MUEPhase.BodyTypes
import DLDS.Compression.SharingFamily.Uniform.MDE.Normal
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.IntroductionTrace
import DLDS.Compression.SharingPaths.InputShapes

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.Ancestry DLDS.Compression.Ancestry.Uniform
namespace DLDS.Size.SharingPaths

theorem consumer_formula_unique {k s u v rest}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (e f : Deduction)
    (he : e∈s.graph.EDGES) (hf : f∈s.graph.EDGES)
    (el : e.START.LEVEL=u.LEVEL) (fl : f.START.LEVEL=u.LEVEL)
    (formula : e.END.FORMULA=f.END.FORMULA) : e.END=f.END := by
  have frame := DLDS.Compression.Ancestry.AncestrySchedule.trace_frame trace (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k)
  have levelE := frame.levels e he
  have levelF := frame.levels f hf
  rw [el] at levelE
  rw [fl] at levelF
  have level : e.END.LEVEL=f.END.LEVEL := by omega
  by_contra different
  have pe : pureHyp s.graph e.END=false := by
    apply Bool.eq_false_iff.mpr
    intro pure
    exact pure_no_incoming pure e he rfl
  have pf : pureHyp s.graph f.END=false := by
    apply Bool.eq_false_iff.mpr
    intro pure
    exact pure_no_incoming pure f hf rfl
  rcases DLDS.Compression.Adaptive.collision_pair s.graph.NODES e.END f.END
    (frame.incidence.attached e he).2 (frame.incidence.attached f hf).2 different level formula with order | order
  · have pendingPair : (e.END,f.END)∈pending .mue s.graph := by
      apply List.mem_mergeSort.mpr
      apply List.mem_filter.mpr
      exact ⟨order,by simp [pe,pf]⟩
    have least := DLDS.Compression.SharingFamily.Prefix.first_least .mue s.graph (u,v) rest head (e.END,f.END) pendingPair
    change u.LEVEL≤e.END.LEVEL at least
    omega
  · have pendingPair : (f.END,e.END)∈pending .mue s.graph := by
      apply List.mem_mergeSort.mpr
      apply List.mem_filter.mpr
      exact ⟨order,by simp [pe,pf]⟩
    have least := DLDS.Compression.SharingFamily.Prefix.first_least .mue s.graph (u,v) rest head (f.END,e.END) pendingPair
    change u.LEVEL≤f.END.LEVEL at least
    omega

theorem consumer_body_shape {k s} (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s)
    (e f : Deduction) (he : e∈s.graph.EDGES) (hf : f∈s.graph.EDGES)
    (levels : e.START.LEVEL=f.START.LEVEL) (different : e.END≠f.END) :
    ∃ shape : BodySchema, e.END.FORMULA=shape.formula ∧
      e.START.FORMULA∈shape.inputs.map Prod.snd := by
  have frame := DLDS.Compression.Ancestry.AncestrySchedule.trace_frame trace (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k)
  obtain ⟨x,q,hq,input,hi,eq⟩ := frame.incidence.presented e he
  have finish : x=e.END := congrArg Deduction.END eq
  have source : input.port=e.START := congrArg Deduction.START eq
  subst x
  have notIntro : introRule q=false := by
    apply Bool.eq_false_iff.mpr
    intro intro
    have isolated := DLDS.Compression.Ancestry.AncestrySchedule.mue_trace_intro_levels trace (DLDS.Compression.Ancestry.AncestrySchedule.initial_intro_levels k)
    have levE := frame.levels e he
    have levF := frame.levels f hf
    have equal : f.END.LEVEL=e.END.LEVEL := by omega
    exact different (isolated (e.END,q) hq intro f.END (frame.incidence.attached f hf).2 equal).symm
  obtain ⟨shape,formula,inputs⟩ := DLDS.Compression.Ancestry.AncestrySchedule.mue_body_types trace e.END q hq notIntro
  refine ⟨shape,formula,?_⟩
  rw [← inputs]
  exact List.mem_map.mpr ⟨input,hi,congrArg Vertex.FORMULA source⟩

theorem three_consumers_collide {k s u v rest}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (e f g : Deduction)
    (he : e∈s.graph.EDGES) (hf : f∈s.graph.EDGES) (hg : g∈s.graph.EDGES)
    (el : e.START.LEVEL=u.LEVEL) (fl : f.START.LEVEL=u.LEVEL) (gl : g.START.LEVEL=u.LEVEL)
    (ef : e.START.FORMULA=f.START.FORMULA) (eg : e.START.FORMULA=g.START.FORMULA) :
    e.END=f.END ∨ e.END=g.END ∨ f.END=g.END := by
  by_contra missing
  have nef : e.END≠f.END := fun h => missing (Or.inl h)
  have neg : e.END≠g.END := fun h => missing (Or.inr (Or.inl h))
  have nfg : f.END≠g.END := fun h => missing (Or.inr (Or.inr h))
  obtain ⟨a,ea,ha⟩ := consumer_body_shape trace e f he hf (el.trans fl.symm) nef
  obtain ⟨b,fb,hb⟩ := consumer_body_shape trace f e hf he (fl.trans el.symm) nef.symm
  obtain ⟨c,gc,hc⟩ := consumer_body_shape trace g e hg he (gl.trans el.symm) neg.symm
  obtain ⟨x,y,catalogue⟩ := two_consumer_shapes e.START.FORMULA a ha
  have ab : a≠b := by
    intro same
    exact nef (consumer_formula_unique trace head e f he hf el fl (ea.trans (same ▸ fb.symm)))
  have ac : a≠c := by
    intro same
    exact neg (consumer_formula_unique trace head e g he hg el gl (ea.trans (same ▸ gc.symm)))
  have bc : b≠c := by
    intro same
    exact nfg (consumer_formula_unique trace head f g hf hg fl gl (fb.trans (same ▸ gc.symm)))
  have aa := catalogue a ha
  have bb := catalogue b (ef ▸ hb)
  have cc := catalogue c (eg ▸ hc)
  rcases aa with rfl | rfl <;> rcases bb with eq | eq <;> rcases cc with eq' | eq' <;> simp_all

end DLDS.Size.SharingPaths
