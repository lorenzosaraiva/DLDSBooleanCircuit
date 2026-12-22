import DLDS.Compression.SharingFamily.MUEPhase.AncestralTrace
import DLDS.Compression.SharingFamily.MUEPhase.RightOrder

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

set_option maxHeartbeats 1200000 in
theorem matched_separate_consumers (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan d u v=.ok p) (separate : p.edgeCase=false) :
    ∀e∈_root_.DLDS.Compression.MixedEliminationContraction.outgoing d u,e.END≠p.rightOutgoing.END := by
  intro e he same
  have boundary := DLDS.Flow.Fusion.matched_boundary d u v p matched
  have commonFalse : (_root_.DLDS.Compression.MixedEliminationContraction.outgoing d u).all (fun e=>e.END==p.rightOutgoing.END)=false := by
    rw [←boundary.outgoingLeft,←boundary.edgeCase,separate]
  have separateFalse : (_root_.DLDS.Compression.MixedEliminationContraction.outgoing d u).all (fun e=>e.END != p.rightOutgoing.END)=false := by
    apply Bool.eq_false_iff.mpr
    intro checked
    have ne : e.END≠p.rightOutgoing.END := by simpa using List.all_eq_true.mp checked e he
    exact ne same
  have pair := DLDS.Flow.Fusion.matched_pair d u v p matched
  have guard : (u != v && u.LEVEL==v.LEVEL && 0<u.LEVEL && u.FORMULA==v.FORMULA)=true := by
    simpa only [Bool.and_eq_true,bne_iff_ne,beq_iff_eq,decide_eq_true_eq,and_assoc] using pair
  cases collapsed : u.COLLAPSED <;> cases rk : DLDS.Compression.Contraction.freshKind d v <;>
    cases lk : DLDS.Compression.Contraction.freshKind d u <;>
    simp only [DLDS.Compression.Contraction.plan,guard,Bool.not_true,Bool.false_eq_true,
      if_false,if_true,Bool.not_false,collapsed,rk,lk,Bind.bind,Except.bind,Pure.pure,Except.pure,
      boundary.outgoingRight,commonFalse,separateFalse,Bool.and_self] at matched
  all_goals repeat' first
    | contradiction
    | (split at matched <;> try simp_all only [Bool.not_false,Bool.not_true,Bool.false_eq_true,if_false,if_true,dif_pos,dif_neg,
        Bind.bind,Except.bind,Pure.pure,Except.pure])

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_separate_empty_right_consumer {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (empty : _root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph v=[])
    (p : DLDS.Compression.Contraction.Plan) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (separate : p.edgeCase=false) :
    _root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph p.rightOutgoing.END=[] := by
  have frame := trace_frame trace (initial_frame k)
  have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
  have boundary := DLDS.Flow.Fusion.matched_boundary _ _ _ _ matched
  have output : p.rightOutgoing∈_root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph v := by rw [boundary.outgoingRight]; simp
  have edge : p.rightOutgoing∈s.graph.EDGES ∧ p.rightOutgoing.START=v := by simpa [_root_.DLDS.Compression.MixedEliminationContraction.outgoing] using output
  have fresh := (mue_deduction_kinds trace head p matched).1
  have endFresh : p.rightOutgoing.END.COLLAPSED=false := by
    cases flag : p.rightOutgoing.END.COLLAPSED with
    | false => rfl
    | true =>
      rcases mue_fresh_context trace v pair.2.1 fresh _ edge.1 edge.2 flag with record|earlier
      · obtain ⟨a,ha,ending⟩ := record
        have found : a∈_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph v := List.mem_filter.mpr ⟨ha,by simpa using ending⟩
        simpa [empty] using found
      · obtain ⟨w,g,hw,hg,gs,ge⟩ := earlier
        have eq := pending_right_first s.graph (List.Nodup.of_map Vertex.NUMBER frame.numbers)
          u v rest head (mue_left_nonpure trace head) w hw
        have left : g∈_root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph u := List.mem_filter.mpr ⟨hg,by simpa using gs.trans eq⟩
        exact False.elim (matched_separate_consumers s.graph u v p matched separate g left ge)
  have listed := (frame.incidence.attached _ edge.1).2
  have template := mue_trace_templates trace (initial_templates k) (initial_selection k).2 _ listed endFresh
  have derived : p.rightOutgoing.END.HYPOTHESIS=false := by
    cases flag : p.rightOutgoing.END.HYPOTHESIS with
    | false => rfl
    | true =>
      have no := template.2 flag
      have found := mem_incoming_of_mem_edges_end_eq p.rightOutgoing.END s.graph edge.1 rfl
      simpa [no] using found
  apply mue_below_fresh_arrivals trace head _ listed endFresh derived
  have level := frame.levels _ edge.1
  rw [edge.2] at level
  omega

end DLDS.Compression.Ancestry.AncestrySchedule
