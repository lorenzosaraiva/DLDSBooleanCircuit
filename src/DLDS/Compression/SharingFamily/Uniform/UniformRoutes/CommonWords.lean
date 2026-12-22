import DLDS.Compression.SharingFamily.Uniform.PureCone
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.SingletonTrace
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.Templates

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily


namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_common_colours {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (collapsed : u.COLLAPSED=true)
    (p : DLDS.Compression.Contraction.Plan) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (common : p.edgeCase=true) :
    ∀e∈s.graph.EDGES,(transportDeduction u v p e).COLOUR=e.COLOUR := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have boundary := DLDS.Flow.Fusion.matched_boundary s.graph u v p matched
  have nonempty := outgoing_exists frame u pair.1 (pending_positive frame member)
  obtain ⟨left,hl⟩ := List.exists_mem_of_ne_nil _ nonempty
  have leftEdge := (DLDS.Compression.Fan.outgoing_member _ _ _).mp hl
  have commonEnd (e : Deduction) (he : e∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph u) : e.END=p.rightOutgoing.END := by
    have all : p.leftOutgoing.all (fun e=>e.END==p.rightOutgoing.END)=true := boundary.edgeCase.symm.trans common
    have selected : e∈p.leftOutgoing := by rw [boundary.outgoingLeft]; exact he
    exact eq_of_beq (List.all_eq_true.mp all e selected)
  have singleton : DLDS.Compression.MixedEliminationContraction.outgoing s.graph u=[left] := by
    apply List.perm_singleton.mp
    apply (List.perm_ext_iff_of_nodup ((trace_selection trace (initial_frame k) (initial_selection k).1 (initial_selection k).2).2.filter _) (by simp)).mpr
    intro e
    constructor
    · intro he
      have edge := (DLDS.Compression.Fan.outgoing_member _ _ _).mp he
      have eq := mue_simple trace e edge.1 left leftEdge.1 (edge.2.trans leftEdge.2.symm) ((commonEnd e he).trans (commonEnd left hl).symm)
      simp [eq]
    · intro he; simpa only [List.mem_singleton.mp he] using hl
  have zeroLeft := (mue_singleton_lambda trace u pair.1 collapsed left singleton).1
  have raw : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES := by
    have h := member; simp only [pending,List.mem_mergeSort,List.mem_filter] at h; exact h.1
  have fresh := (trace_selection trace (initial_frame k) (initial_selection k).1 (initial_selection k).2).1 u v raw
  have ordinary := (mue_trace_ports trace (initial_ports k) v pair.2.1 fresh).1
  intro e he
  by_cases eu : e.START=u
  · have eq : e=left := by
      have present := (DLDS.Compression.Fan.outgoing_member _ _ _).mpr ⟨he,eu⟩
      rw [singleton] at present; exact List.mem_singleton.mp present
    have zero : e.COLOUR=0 := eq ▸ zeroLeft
    simp [transportDeduction,transportUse,common,eu,zero]
  · by_cases ev : e.START=v
    · have zero := (ordinary e he ev).1
      simp [transportDeduction,transportUse,common,eu,ev,zero]
    · simp [transportDeduction,transportUse,eu,ev]


end DLDS.Compression.Ancestry.AncestrySchedule

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_fresh_guards {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (rest : List (Vertex×Vertex)) (head : pending .mue s.graph=(u,v)::rest) :
    v.COLLAPSED=false ∧ (∃kind,DLDS.Compression.Contraction.freshKind s.graph v=some kind) ∧
    (∃e,DLDS.Compression.MixedEliminationContraction.outgoing s.graph v=[e] ∧ DLDS.Compression.Contraction.attachedFresh s.graph v e=true) ∧
    DLDS.Compression.Fan.pureConeB s v=true := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have raw : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES := by
    have found := member
    simp only [pending,List.mem_mergeSort,List.mem_filter] at found
    exact found.1
  have fresh := (trace_selection trace (initial_frame k) (initial_selection k).1 (initial_selection k).2).1 u v raw
  have positive := pending_positive (trace_frame trace (initial_frame k)) member
  obtain ⟨e,out,_⟩ := mue_fresh_singleton trace v pair.2.1 (by omega) fresh
  exact ⟨fresh,mue_fresh_kind trace u v member v pair.2.1 (by omega) fresh,
    ⟨e,out,mue_fresh_attached trace v pair.2.1 fresh e (by rw [out]; simp)⟩,
    mue_pure_cone trace u v member⟩


end DLDS.Compression.Ancestry.AncestrySchedule

end
