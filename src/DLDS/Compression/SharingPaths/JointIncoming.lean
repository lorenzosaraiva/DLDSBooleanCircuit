import DLDS.Compression.SharingFamily.MUEPhase.Joint.Geometry
import DLDS.Compression.SharingPaths.DeductionIncoming

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.Ancestry DLDS.Compression.Ancestry.Uniform
namespace DLDS.Size.SharingPaths

theorem joint_edge_zero (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (common : Deduction) (tail : List Deduction)
    (head : p.common=common::tail) (e : Deduction)
    (which : e=common ∨ e=p.freshUse) :
    (DLDS.Compression.JointRecolour.edgeMap
      (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common)
      (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p e)).COLOUR=0 := by
  have geo := fan_common_geometry s u v p matched common tail head
  have pair := (DLDS.Compression.Fan.plan_checks s u v p matched).1
  have different : common≠p.freshUse := by
    intro eq
    exact pair (geo.2.1.symm.trans ((congrArg Deduction.START eq).trans geo.2.2.2.2.2.2))
  rcases which with rfl | rfl
  · simp [DLDS.Compression.SharingFamily.Preservation.fanEdge,different,DLDS.Compression.JointRecolour.edgeMap]
  · have mapped : DLDS.Compression.SharingFamily.Preservation.fanEdge u v p p.freshUse=
        _root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common := by
      simp [DLDS.Compression.SharingFamily.Preservation.fanEdge,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,geo.2.1,geo.2.2.1,
        geo.2.2.2.1,geo.2.2.2.2.1,geo.2.2.2.2.2.2,location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]
    rw [mapped]
    simp [DLDS.Compression.JointRecolour.edgeMap]

theorem joint_common_zero {k s u v rest}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s)
    (runHead : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (common : Deduction) (tail : List Deduction)
    (head : p.common=common::tail) :
    ∀ e∈s.graph.EDGES, ∀ f∈s.graph.EDGES, e.END=f.END → e.START≠f.START →
      (e.START=u ∨ e.START=v) → (f.START=u ∨ f.START=v) →
      (DLDS.Compression.JointRecolour.edgeMap
        (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common)
        (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p e)).COLOUR=0 := by
  intro e he f hf ends ne se sf
  have geo := fan_common_geometry s u v p matched common tail head
  have presentation := DLDS.Compression.Fan.plan_presentation s u v p matched
  have right : ∀ g∈s.graph.EDGES, g.START=v → g=p.freshUse := by
    intro g hg start
    have hm := (DLDS.Compression.Fan.outgoing_member s.graph v g).mpr ⟨hg,start⟩
    rw [presentation.fresh] at hm
    exact List.mem_singleton.mp hm
  apply joint_edge_zero s u v p matched common tail head e
  rcases se with eu | ev
  · rcases sf with fu | fv
    · exact False.elim (ne (eu.trans fu.symm))
    · have eq := right f hf fv
      left
      exact DLDS.Compression.Ancestry.AncestrySchedule.mue_simple trace e he common geo.1 (eu.trans geo.2.1.symm)
        (ends.trans ((congrArg Deduction.END eq).trans geo.2.2.1.symm))
  · exact Or.inr (right e he ev)

theorem joint_preserves_zero (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (rightFresh : v.COLLAPSED=false) (selected : Deduction) :
    ∀ e∈s.graph.EDGES, e.START.COLLAPSED=true → e.COLOUR=0 →
      (DLDS.Compression.JointRecolour.edgeMap selected (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p e)).COLOUR=0 := by
  intro e he flag colour
  have presentation := DLDS.Compression.Fan.plan_presentation s u v p matched
  have checks := DLDS.Compression.Fan.plan_checks s u v p matched
  have src : p.freshUse.START=v := by
    have hm : p.freshUse∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph v := by rw [presentation.fresh]; simp
    exact (DLDS.Compression.Fan.outgoing_member s.graph v p.freshUse).mp hm |>.2
  have different : e≠p.freshUse := by
    intro eq
    have vf : v.COLLAPSED=false := rightFresh
    rw [eq,src,vf] at flag
    contradiction
  have zero : (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p e).COLOUR=0 := by
    simp [DLDS.Compression.SharingFamily.Preservation.fanEdge,different,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,colour]
  unfold DLDS.Compression.JointRecolour.edgeMap
  split
  · rfl
  · exact zero

theorem joint_incoming_peers {k s u v rest z}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s)
    (runHead : pending .mue s.graph=(u,v)::rest)
    (chosen : joint s u v=some z) (before : IncomingPeers s.graph) :
    IncomingPeers z.graph := by
  have frame := DLDS.Compression.Ancestry.AncestrySchedule.trace_frame trace (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k)
  have pair := pending_pair .mue s.graph u v (by rw [runHead]; simp)
  unfold joint at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption,Bind.bind,Option.bind] at chosen
    cases hc : p.common with
    | nil => simp [hc] at chosen
    | cons common tail =>
      have geo := fan_common_geometry s u v p hp common tail hc
      let selected := _root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common
      have source : selected.START=DLDS.Compression.Contraction.replacement u v := by
        simp [selected,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,geo.2.1]
      have mapping := (fan_collapse s u v p pair.2.2.1 pair.2.2.2.2 hp).recolour selected source
      have result := incoming_peers_collapse mapping frame.incidence.attached frame.numbers
        pair.1 before (selected_input_peers trace runHead)
        (joint_preserves_zero s u v p hp (DLDS.Compression.Ancestry.AncestrySchedule.mue_fresh_guards trace u v rest runHead).1 selected)
        (joint_common_zero trace runHead p hp common tail hc)
      simp only [hc] at chosen
      repeat' first | contradiction | split at chosen | dsimp at chosen
      all_goals cases chosen; exact result

end DLDS.Size.SharingPaths
