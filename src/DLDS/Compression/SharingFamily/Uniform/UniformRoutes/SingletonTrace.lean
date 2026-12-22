import DLDS.Compression.SharingFamily.Uniform.Singleton
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.SimpleTrace

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_next_fresh_singleton {k s u v name z} (frame : Frame k s)
    (member : (u,v)∈pending .mue s.graph) (chosen : next .mue s u v=some (name,z)) :
    ∀e,DLDS.Compression.MixedEliminationContraction.outgoing z.graph (DLDS.Compression.Contraction.replacement u v)=[e] → e.COLOUR=0 ∧ e.DEPENDENCY=[] := by
  have pair := pending_pair .mue s.graph u v member
  simp only [next] at chosen
  split at chosen
  · rename_i p hp
    split at chosen
    · cases chosen; exact deduction_fresh_singleton s u v p frame pair.1 hp
    · contradiction
  · cases h : joint s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact joint_fresh_singleton s u v out h

theorem mue_next_singleton_lambda {k s u v name z} (frame : Frame k s)
    (frontier : OrderedFrontier s.graph) (before : SingletonLambda s.graph) (nodup : s.graph.EDGES.Nodup)
    (member : (u,v)∈pending .mue s.graph) (chosen : next .mue s u v=some (name,z)) : SingletonLambda z.graph := by
  have pair := pending_pair .mue s.graph u v member
  obtain ⟨change,mapping⟩ := mue_next_map pair.2.2.1 pair.2.2.2.2 chosen
  exact singleton_lambda_transport mapping frame frontier before nodup member (mue_next_fresh_singleton frame member chosen)

theorem mue_action_singleton_lambda {k s u v rest} (frame : Frame k s)
    (frontier : OrderedFrontier s.graph) (before : SingletonLambda s.graph) (nodup : s.graph.EDGES.Nodup)
    (head : pending .mue s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action .mue s u v=some a) : SingletonLambda a.next.graph ∧ a.next.graph.EDGES.Nodup := by
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact ⟨mue_next_singleton_lambda frame frontier before nodup (by rw [head]; simp) h,
        (next_lists .mue s u v name z h).2⟩
    · contradiction

theorem mue_trace_singleton_lambda {k s z} (trace : Trace .mue s z) (frame : Frame k s)
    (frontier : OrderedFrontier s.graph) (before : SingletonLambda s.graph) (nodup : s.graph.EDGES.Nodup) : SingletonLambda z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih =>
    have child := mue_action_singleton_lambda frame frontier before nodup head a chosen
    exact ih (action_frame frame head a chosen) (mue_action_frontier frontier head a chosen) child.1 child.2

theorem initial_singleton_lambda (k : Nat) : SingletonLambda (initial k).graph := by
  intro x hx collapsed
  have fresh := DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph_nodes_uncollapsed (DLDS.Size.SharingFamily.tree k) x hx
  rw [fresh] at collapsed; contradiction

theorem mue_singleton_lambda {k s} (trace : Trace .mue (initial k) s) : SingletonLambda s.graph :=
  mue_trace_singleton_lambda trace (initial_frame k) (initial_frontier k) (initial_singleton_lambda k) (initial_selection k).2

theorem mue_joint_overlap_guard {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (member : (u,v)∈pending .mue s.graph) (collapsed : u.COLLAPSED=true)
    (p : DLDS.Compression.Fan.Plan) (matched : DLDS.Compression.Fan.plan s u v=.ok p) (common : Deduction) (rest : List Deduction)
    (head : p.common=common::rest) :
    (p.common.length >= p.priorUses.length && !(common.COLOUR==0 && common.DEPENDENCY.isEmpty))=false := by
  have pair := pending_pair .mue s.graph u v member
  have presentation := DLDS.Compression.Fan.plan_presentation s u v p matched
  have nodup : (p.priorUses.map Deduction.END).Nodup := by rw [presentation.prior]; exact mue_consumer_unique trace u
  have sub : p.common.Sublist p.priorUses := by rw [presentation.groups]; exact List.filter_sublist
  have commonNodup := nodup.sublist (sub.map Deduction.END)
  have commonEnd (e : Deduction) (he : e∈p.common) : e.END=p.freshUse.END := by
    have full := List.mem_filter.mp (presentation.groups ▸ he)
    exact eq_of_beq full.2
  have empty : rest=[] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro e he
    have never : common.END∉rest.map Deduction.END := (List.nodup_cons.mp (by simpa only [head,List.map_cons] using commonNodup)).1
    have equal : e.END=common.END := (commonEnd e (by rw [head]; simp [he])).trans (commonEnd common (by rw [head]; simp)).symm
    exact never (List.mem_map.mpr ⟨e,he,equal⟩)
  by_cases large : p.priorUses.length≤p.common.length
  · have bound : p.priorUses.length≤1 := by simpa [head,empty] using large
    have present : common∈p.priorUses := (List.mem_filter.mp (presentation.groups ▸ (show common∈p.common by rw [head]; simp))).1
    have singleton : p.priorUses=[common] := by
      cases prior : p.priorUses with
      | nil => simp [prior] at present
      | cons e tail =>
        have tailEmpty : tail=[] := List.eq_nil_of_length_eq_zero (by simp only [prior,List.length_cons] at bound; omega)
        rw [tailEmpty] at prior
        have equal : common=e := by simpa only [prior,List.mem_singleton] using present
        simp only [tailEmpty,equal]
    have lambda := mue_singleton_lambda trace u pair.1 collapsed common (presentation.prior.symm.trans singleton)
    simp [lambda.1,lambda.2]
  · simp [large]

end DLDS.Compression.Ancestry.AncestrySchedule
