import DLDS.Compression.SharingFamily.Uniform.NonemptyPaths
import DLDS.Compression.SharingFamily.Uniform.PureCone
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.IntroductionTrace
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.Labels
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.SimpleTrace
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.Templates

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Compression.SharingDependencyCoherence DLDS.Flow.AuthorizedDependencyCoherence
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_fan_available {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (member : (u,v)∈pending .mue s.graph) (collapsed : u.COLLAPSED=true) :
    ∃p,DLDS.Compression.Fan.plan s u v=.ok p := by
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have positive := pending_positive frame member
  have raw : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES := by
    have found := member
    simp only [pending,List.mem_mergeSort,List.mem_filter] at found
    exact found.1
  have fresh := (trace_selection trace (initial_frame k) (initial_selection k).1 (initial_selection k).2).1 u v raw
  obtain ⟨kind,recognized⟩ := mue_fresh_kind trace u v member v pair.2.1 (by omega) fresh
  obtain ⟨out,outgoing,zero,nonempty⟩ := mue_fresh_singleton trace v pair.2.1 (by omega) fresh
  have attached := mue_fresh_attached trace v pair.2.1 fresh out (by rw [outgoing]; simp)
  have priorNonempty := outgoing_exists frame u pair.1 positive
  have priorAttached : (DLDS.Compression.MixedEliminationContraction.outgoing s.graph u).all (fun e=>s.graph.NODES.contains e.END && e.END.LEVEL+1==u.LEVEL)=true := by
    apply List.all_eq_true.mpr
    intro e he
    have edge := (DLDS.Compression.Fan.outgoing_member _ _ _).mp he
    have target := (frame.incidence.attached e edge.1).2
    have level := frame.levels e edge.1
    rw [edge.2] at level
    simp [List.contains_iff_mem,target,level]
  have consumers := mue_consumer_unique trace u
  have cone := mue_pure_cone trace u v member
  have heads : (_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph v).all (fun a=>a.COLOURS.head?==some 0)=true := by
    apply List.all_eq_true.mpr
    intro a ha
    simp [mue_arrival_heads trace v pair.2.1 fresh a ha]
  have labels := mue_trace_labels trace (initial_labels k)
  have outEdge : out∈s.graph.EDGES ∧ out.START=v := by
    apply (DLDS.Compression.Fan.outgoing_member _ _ _).mp
    rw [outgoing]; simp
  have outLabel : out.DEPENDENCY=Γ k v := by
    rcases labels out outEdge.1 with empty|same
    · contradiction
    · simpa only [outEdge.2] using same
  have labelGuard :
      let common := (DLDS.Compression.MixedEliminationContraction.outgoing s.graph u).filter (fun e=>e.END==out.END)
      let label := match common with | [] => out.DEPENDENCY | e::_ => e.DEPENDENCY
      (label.isEmpty || depSetEq out.DEPENDENCY label)=true := by
    dsimp only
    cases common : (DLDS.Compression.MixedEliminationContraction.outgoing s.graph u).filter (fun e=>e.END==out.END) with
    | nil => simp [depSetEq_self]
    | cons e rest =>
      have he : e∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph u :=
        (List.mem_filter.mp (show e∈(DLDS.Compression.MixedEliminationContraction.outgoing s.graph u).filter (fun e=>e.END==out.END) by rw [common]; simp)).1
      have edge := (DLDS.Compression.Fan.outgoing_member _ _ _).mp he
      rcases labels e edge.1 with empty|same
      · simp [empty]
      · have gamma := identification_compatible k u v pair.2.2.2.1 pair.2.2.2.2
        have eq : e.DEPENDENCY=out.DEPENDENCY := by simpa only [edge.2,gamma,←outLabel] using same
        simp [eq,depSetEq_self]
  have guard : (s.graph.NODES.contains u && s.graph.NODES.contains v && u !=v &&
      u.COLLAPSED && !v.COLLAPSED && u.LEVEL==v.LEVEL && 0<u.LEVEL && u.FORMULA==v.FORMULA)=true := by
    simp [List.contains_iff_mem,pair.1,pair.2.1,pair.2.2.1,collapsed,fresh,pair.2.2.2.1,positive,pair.2.2.2.2]
    omega
  have priorNotEmpty : (DLDS.Compression.MixedEliminationContraction.outgoing s.graph u).isEmpty=false := by
    cases prior : DLDS.Compression.MixedEliminationContraction.outgoing s.graph u with
    | nil => exact False.elim (priorNonempty prior)
    | cons e rest => rfl
  dsimp only at labelGuard
  simp only [DLDS.Compression.Fan.plan,guard,Bool.not_true,Bool.false_eq_true,if_false,recognized,outgoing,
    attached,priorAttached,consumers,decide_true,cone,heads,priorNotEmpty,labelGuard,Bind.bind,Except.bind,Pure.pure,Except.pure]
  cases common : (DLDS.Compression.MixedEliminationContraction.outgoing s.graph u).filter (fun e=>e.END==out.END) with
  | nil =>
    simp only [common] at labelGuard ⊢
    simp only [labelGuard,Bool.not_true,Bool.false_eq_true,if_false]
    exact ⟨_,rfl⟩
  | cons e rest =>
    simp only [common] at labelGuard ⊢
    simp only [labelGuard,Bool.not_true,Bool.false_eq_true,if_false]
    exact ⟨_,rfl⟩

theorem mue_deduction_action {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (member : (u,v)∈pending .mue s.graph) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) :
    ∃a,action .mue s u v=some a ∧ a.next=deduction s u v p := by
  have support := mue_matched_supported trace u v member p matched
  have nextEq : next .mue s u v=some (p.ruleName++"+ancestry-paths",deduction s u v p) := by simp [next,matched,support]
  exact action_exists_of_next .mue s u v (pending_pair .mue s.graph u v member).2.1 _ _ nextEq

end DLDS.Compression.Ancestry.AncestrySchedule
