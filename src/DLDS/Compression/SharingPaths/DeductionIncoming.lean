import DLDS.Compression.SharingFamily.MUEPhase.AncestralPeers
import DLDS.Compression.SharingFamily.MUEPhase.Rule.Paths
import DLDS.Compression.SharingPaths.PeerTransport

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.Ancestry DLDS.Compression.Ancestry.Uniform
namespace DLDS.Size.SharingPaths

theorem selected_input_peers {k s u v rest}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) :
    ∀ e∈s.graph.EDGES, (e.END=u ∨ e.END=v) →
      ∃ f∈s.graph.EDGES, (f.END=u ∨ f.END=v) ∧
        location u v f.START≠location u v e.START ∧ f.START.FORMULA=e.START.FORMULA := by
  intro e he selected
  obtain ⟨f,hf,which,_,ne,level,formula⟩ := DLDS.Compression.Ancestry.AncestrySchedule.mue_input_peer trace head e he selected
  have frame := DLDS.Compression.Ancestry.AncestrySchedule.trace_frame trace (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k)
  have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
  have lev := frame.levels e he
  have above : v.LEVEL < e.START.LEVEL := by
    rcases selected with selected | selected <;> rw [selected] at lev <;> omega
  refine ⟨f,hf,which,?_,formula⟩
  rw [location_above u v e.START pair.2.2.2.1 above,
      location_above u v f.START pair.2.2.2.1 (by omega)]
  exact ne

theorem deduction_common_case (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan d u v=.ok p)
    (e f : Deduction) (he : e∈d.EDGES) (hf : f∈d.EDGES)
    (left : e.START=u) (right : f.START=v) (ends : e.END=f.END) :
    p.edgeCase=true := by
  rcases deduction_separation d u v p matched with common | separate
  · exact common
  · have boundary := DLDS.Flow.Fusion.matched_boundary d u v p matched
    have hm : e∈p.leftOutgoing := by
      rw [boundary.outgoingLeft]
      exact List.mem_filter.mpr ⟨he,by simp [left]⟩
    have eq : f=p.rightOutgoing := by
      have member : f∈_root_.DLDS.Compression.MixedEliminationContraction.outgoing d v := List.mem_filter.mpr ⟨hf,by simp [right]⟩
      simpa only [boundary.outgoingRight,List.mem_singleton] using member
    have distinct := List.all_eq_true.mp separate e hm
    simp [ends,eq] at distinct

theorem deduction_common_zero (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan d u v=.ok p) :
    ∀ e∈d.EDGES, ∀ f∈d.EDGES, e.END=f.END → e.START≠f.START →
      (e.START=u ∨ e.START=v) → (f.START=u ∨ f.START=v) →
      (transportDeduction u v p e).COLOUR=0 := by
  intro e he f hf ends ne se sf
  have common : p.edgeCase=true := by
    rcases se with eu | ev <;> rcases sf with fu | fv
    · exact False.elim (ne (eu.trans fu.symm))
    · exact deduction_common_case d u v p matched e f he hf eu fv ends
    · exact deduction_common_case d u v p matched f e hf he fu ev ends.symm
    · exact False.elim (ne (ev.trans fv.symm))
  rcases se with source | source <;>
    simp [transportDeduction,transportUse,source,common]

theorem deduction_preserves_zero {k s u v rest}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) :
    ∀ e∈s.graph.EDGES, e.START.COLLAPSED=true → e.COLOUR=0 →
      (transportDeduction u v p e).COLOUR=0 := by
  intro e he flag colour
  have kinds := DLDS.Compression.Ancestry.AncestrySchedule.mue_deduction_kinds trace head p matched
  by_cases eu : e.START=u
  · have collapsed : u.COLLAPSED=true := eu ▸ flag
    have kind : p.leftKind=.extended := by simpa only [collapsed,↓reduceIte] using kinds.2.2
    simp [transportDeduction,transportUse,eu,kind,colour]
  · have ev : e.START≠v := by intro eq; have h := eq ▸ flag; rw [kinds.1] at h; contradiction
    simp [transportDeduction,transportUse,eu,ev,colour]

theorem deduction_incoming_peers {k s u v rest}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (before : IncomingPeers s.graph) : IncomingPeers (DLDS.Compression.Ancestry.deduction s u v p).graph := by
  have frame := DLDS.Compression.Ancestry.AncestrySchedule.trace_frame trace (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k)
  have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
  exact incoming_peers_collapse (deduction_collapse s u v p matched)
    frame.incidence.attached frame.numbers pair.1 before (selected_input_peers trace head)
    (deduction_preserves_zero trace head p matched) (deduction_common_zero s.graph u v p matched)

end DLDS.Size.SharingPaths
