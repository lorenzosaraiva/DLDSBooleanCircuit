import DLDS.Compression.SharingFamily.Uniform.Coverage.FanCoverage
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.SingletonTrace

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

theorem fresh_hyp_pure {d : Graph} {v : Vertex}
    (matched : DLDS.Compression.Contraction.freshKind d v=some .hypothesis) : pureHyp d v=true := by
  unfold DLDS.Compression.Contraction.freshKind at matched
  split at matched
  · contradiction
  · dsimp only at matched
    split at matched
    · contradiction
    · split at matched
      · rename_i empty
        split at matched
        · rename_i hyp
          exact pure_of_empty hyp empty
        · contradiction
      · repeat' first | contradiction | split at matched
      · split at matched <;> contradiction
      · contradiction

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

/-- A collapsed-left fan with no common consumer must be handled by the
unchanged separate Contraction branch. All of its guards are derived. -/
theorem mue_separate_deduction {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (member : (u,v)∈pending .mue s.graph) (collapsed : u.COLLAPSED=true)
    (p : DLDS.Compression.Fan.Plan) (matched : DLDS.Compression.Fan.plan s u v=.ok p) (empty : p.common=[]) :
    ∃q,DLDS.Compression.Contraction.plan s.graph u v=.ok q := by
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have positive := pending_positive frame member
  have presentation := DLDS.Compression.Fan.plan_presentation s u v p matched
  have raw : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES := by
    have found := member
    simp only [pending,List.mem_mergeSort,List.mem_filter] at found
    exact found.1
  have fresh := (trace_selection trace (initial_frame k) (initial_selection k).1 (initial_selection k).2).1 u v raw
  obtain ⟨kind,recognized⟩ := mue_fresh_kind trace u v member v pair.2.1 (by omega) fresh
  have attached := mue_fresh_attached trace v pair.2.1 fresh p.freshUse (by rw [presentation.fresh]; simp)
  have priorNonempty := outgoing_exists frame u pair.1 positive
  have priorNotEmpty : (DLDS.Compression.MixedEliminationContraction.outgoing s.graph u).isEmpty=false := by
    cases out : DLDS.Compression.MixedEliminationContraction.outgoing s.graph u with
    | nil => exact False.elim (priorNonempty out)
    | cons e rest => rfl
  have priorAttached : (DLDS.Compression.MixedEliminationContraction.outgoing s.graph u).all (fun e=>s.graph.NODES.contains e.END && e.END.LEVEL+1==u.LEVEL)=true := by
    apply List.all_eq_true.mpr
    intro e he
    have edge := (DLDS.Compression.Fan.outgoing_member _ _ _).mp he
    have target := (frame.incidence.attached e edge.1).2
    have level := frame.levels e edge.1
    rw [edge.2] at level
    simp [target,level]
  have different : ∀e∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph u,e.END≠p.freshUse.END := by
    intro e he same
    have present : e∈p.common := by rw [presentation.groups,presentation.prior]; simp [he,same]
    simpa [empty] using present
  have separate : (DLDS.Compression.MixedEliminationContraction.outgoing s.graph u).all (fun e=>e.END != p.freshUse.END)=true := by
    apply List.all_eq_true.mpr
    intro e he; simp [different e he]
  have notCommon : (DLDS.Compression.MixedEliminationContraction.outgoing s.graph u).all (fun e=>e.END==p.freshUse.END)=false := by
    cases out : DLDS.Compression.MixedEliminationContraction.outgoing s.graph u with
    | nil => exact False.elim (priorNonempty out)
    | cons e rest => simp [out,different e (by rw [out]; simp)]
  have heads : (_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph v).all (fun a=>a.COLOURS.head?==some 0)=true := by
    apply List.all_eq_true.mpr
    intro a ha; simp [mue_arrival_heads trace v pair.2.1 fresh a ha]
  have sources := (trace_sources trace (initial_frame k) (initial_sources k).1 (initial_sources k).2).2
  have hypLabel : (kind==.hypothesis && p.freshUse.DEPENDENCY !=[v.FORMULA])=false := by
    by_cases hyp : kind=.hypothesis
    · subst kind
      have pure := fresh_hyp_pure recognized
      have edge := (DLDS.Compression.Fan.outgoing_member _ _ _).mp (show p.freshUse∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph v by rw [presentation.fresh]; simp)
      have label := (sources v pair.2.1 pure).1 p.freshUse edge.1 edge.2
      simp [label.2]
    · simp [hyp]
  have defer : (u.COLLAPSED && u.HYPOTHESIS && (_root_.DLDS.Compression.MixedEliminationContraction.incoming s.graph u).isEmpty &&
      kind==.hypothesis && !(_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph v).isEmpty)=false := by
    by_cases hyp : kind=.hypothesis
    · subst kind
      have pure := fresh_hyp_pure recognized
      have keep := member
      simp only [pending,List.mem_mergeSort,List.mem_filter] at keep
      have left : pureHyp s.graph u=false := by
        cases h : pureHyp s.graph u <;> simp_all
      simpa [collapsed,pureHyp,Bool.and_assoc] using congrArg (fun b=>b && !(_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph v).isEmpty) left
    · simp [hyp]
  have guard : (u != v && u.LEVEL==v.LEVEL && 0<u.LEVEL && u.FORMULA==v.FORMULA)=true := by
    simp [pair.2.2.1,pair.2.2.2.1,positive,pair.2.2.2.2]
    omega
  have freshOut : _root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph v=[p.freshUse] := presentation.fresh
  change (_root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph u).isEmpty=false at priorNotEmpty
  change (_root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph u).all (fun e=>s.graph.NODES.contains e.END && e.END.LEVEL+1==u.LEVEL)=true at priorAttached
  change (_root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph u).all (fun e=>e.END != p.freshUse.END)=true at separate
  change (_root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph u).all (fun e=>e.END==p.freshUse.END)=false at notCommon
  have extendedHyp : (DLDS.Compression.Contraction.Kind.extended==.hypothesis)=false := rfl
  have extendedNe : (DLDS.Compression.Contraction.Kind.extended != .extended)=false := rfl
  simp only [collapsed,Bool.true_and] at defer
  simp only [DLDS.Compression.Contraction.plan,guard,collapsed,recognized,freshOut,attached,hypLabel,priorNotEmpty,
    priorAttached,defer,notCommon,separate,heads,extendedHyp,extendedNe,beq_self_eq_true,Bind.bind,Except.bind,Pure.pure,Except.pure,
    Bool.not_true,Bool.not_false,Bool.false_eq_true,if_false,if_true,Bool.false_and,Bool.true_and,
    Bool.and_false,Bool.and_true,Bool.false_or,Bool.or_false]
  exact ⟨_,rfl⟩

theorem mue_collapsed_action {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (collapsed : u.COLLAPSED=true) :
    ∃a,action .mue s u v=some a := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  cases hp : DLDS.Compression.Contraction.plan s.graph u v with
  | ok q => obtain ⟨a,ha,_⟩ := mue_deduction_action trace u v member q hp; exact ⟨a,ha⟩
  | error err =>
    obtain ⟨p,matched⟩ := mue_fan_available trace u v member collapsed
    cases common : p.common with
    | nil => obtain ⟨q,hq⟩ := mue_separate_deduction trace u v member collapsed p matched common; rw [hp] at hq; contradiction
    | cons edge tail =>
      have overlap := mue_joint_overlap_guard trace u v member collapsed p matched edge tail common
      have frame := trace_frame trace (initial_frame k)
      obtain ⟨a,ha,_⟩ := fan_action s u v rest frame head err hp p matched edge tail common overlap
      exact ⟨a,ha⟩

end DLDS.Compression.Ancestry.AncestrySchedule
