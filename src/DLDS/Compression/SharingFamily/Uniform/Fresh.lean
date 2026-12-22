import DLDS.Compression.SharingFamily.Uniform.MDE.Complete

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Compression.Ancestry.Uniform

def FreshPorts (d : Graph) : Prop := ∀ x∈d.NODES,x.COLLAPSED=false →
  (∀ e∈d.EDGES,e.START=x → e.COLOUR=0 ∧ e.DEPENDENCY≠[]) ∧
  (∀ e∈d.EDGES,∀ g∈d.EDGES,e.START=x → g.START=x → e=g)

theorem CollapseMap.fresh_ports {d target u v fresh f change}
    (m : CollapseMap d target u v fresh f change) (before : FreshPorts d) : FreshPorts target := by
  intro x hx freshFlag
  have notFresh : x≠fresh := by intro eq; rw [eq,m.collapsed] at freshFlag; contradiction
  obtain ⟨prior,ho,eq⟩ := m.nodes x hx
  have fixed : prior=x := (m.fixed (by simpa [eq] using notFresh)).symm.trans eq
  subst prior
  have original := before x ho freshFlag
  have preimage (e : Deduction) (he : e∈target.EDGES) (start : e.START=x) :
      ∃ prior∈d.EDGES,change prior=e ∧ prior.START=x := by
    obtain ⟨prior,ho,rfl⟩ := m.edges e he
    have start' : f prior.START=x := by simpa only [m.start] using start
    exact ⟨prior,ho,rfl,(m.fixed (by simpa [start'] using notFresh)).symm.trans start'⟩
  constructor
  · intro e he start
    obtain ⟨prior,ho,rfl,source⟩ := preimage e he start
    have fields := m.ordinary prior (by simpa [source,eq] using notFresh)
    have facts := original.1 prior ho source
    exact ⟨fields.1.trans facts.1,by simpa only [fields.2] using facts.2⟩
  · intro e he g hg es gs
    obtain ⟨prior,ho,rfl,source⟩ := preimage e he es
    obtain ⟨prior',ho',rfl,source'⟩ := preimage g hg gs
    rw [original.2 prior ho prior' ho' source source']

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_next_map {s u v name z} (different : u≠v) (same : u.FORMULA=v.FORMULA)
    (chosen : next .mue s u v=some (name,z)) :
    ∃ change,CollapseMap s.graph z.graph u v (DLDS.Compression.Contraction.replacement u v) (location u v) change := by
  simp only [next] at chosen
  split at chosen
  · rename_i p hp
    split at chosen
    · cases chosen; exact ⟨_,deduction_collapse s u v p hp⟩
    · contradiction
  · cases h : joint s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact joint_collapse s u v out different same h

theorem mue_action_ports {s u v rest} (before : FreshPorts s.graph)
    (head : pending .mue s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action .mue s u v=some a) : FreshPorts a.next.graph := by
  have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen
      obtain ⟨change,mapping⟩ := mue_next_map pair.2.2.1 pair.2.2.2.2 h
      exact mapping.fresh_ports before
    · contradiction

theorem mue_trace_ports {s z} (trace : Trace .mue s z) (before : FreshPorts s.graph) : FreshPorts z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih => exact ih (mue_action_ports before head a chosen)

theorem initial_ports (k : Nat) : FreshPorts (initial k).graph := by
  intro x hx fresh
  constructor
  · intro e he source
    exact ⟨ndTreeToGraph_edges_colour_zero (DLDS.Size.SharingFamily.tree k) e he,DLDS.Size.SharingFamily.nonempty_labels k e he⟩
  · intro e he g hg es gs
    exact DLDS.Flow.First.tree_outgoing_unique (DLDS.Size.SharingFamily.tree k) e g he hg (es.trans gs.symm)

theorem mue_fresh_singleton {k s} (trace : Trace .mue (initial k) s)
    (x : Vertex) (listed : x∈s.graph.NODES) (positive : 0<x.LEVEL) (fresh : x.COLLAPSED=false) :
    ∃ e,DLDS.Compression.MixedEliminationContraction.outgoing s.graph x=[e] ∧ e.COLOUR=0 ∧ e.DEPENDENCY≠[] := by
  have frame := trace_frame trace (initial_frame k)
  have ports := mue_trace_ports trace (initial_ports k)
  have nonempty := outgoing_exists frame x listed positive
  have nodup := (trace_selection trace (initial_frame k) (initial_selection k).1 (initial_selection k).2).2
  have unique := (ports x listed fresh).2
  cases out : DLDS.Compression.MixedEliminationContraction.outgoing s.graph x with
  | nil => exact False.elim (nonempty out)
  | cons e rest =>
    have edge := ((DLDS.Compression.Fan.outgoing_member _ _ _).mp (show e∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph x by rw [out]; simp))
    have empty : rest=[] := by
      cases rest with
      | nil => rfl
      | cons g tail =>
        have other := ((DLDS.Compression.Fan.outgoing_member _ _ _).mp (show g∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph x by rw [out]; simp))
        have eq := unique e edge.1 g other.1 edge.2 other.2
        have noDup : (DLDS.Compression.MixedEliminationContraction.outgoing s.graph x).Nodup := nodup.filter _
        simp [out,eq] at noDup
    subst rest
    exact ⟨e,rfl,(ports x listed fresh).1 e edge.1 edge.2⟩

end DLDS.Compression.Ancestry.AncestrySchedule
