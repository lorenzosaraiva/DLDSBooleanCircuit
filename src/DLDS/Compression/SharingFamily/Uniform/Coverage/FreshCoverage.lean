import DLDS.Compression.SharingFamily.Uniform.Coverage.CollapsedCoverage

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_hyp_label {k s} (trace : Trace .mue (initial k) s) (x : Vertex) (listed : x∈s.graph.NODES)
    (kind : DLDS.Compression.Contraction.Kind) (recognized : DLDS.Compression.Contraction.freshKind s.graph x=some kind)
    (out : Deduction) (member : out∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph x) :
    (kind==.hypothesis && out.DEPENDENCY !=[x.FORMULA])=false := by
  by_cases hyp : kind=.hypothesis
  · subst kind
    have sources := (trace_sources trace (initial_frame k) (initial_sources k).1 (initial_sources k).2).2
    have edge := (DLDS.Compression.Fan.outgoing_member _ _ _).mp member
    have label := (sources x listed (fresh_hyp_pure recognized)).1 out edge.1 edge.2
    simp [label.2]
  · simp [hyp]

/-- For a fresh-left MUE pair, the only extra condition required by the
Contraction matcher is ancestry context when the two immediate consumers agree. -/
theorem mue_fresh_deduction {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (member : (u,v)∈pending .mue s.graph) (freshU : u.COLLAPSED=false)
    (context : ∀lo ro,DLDS.Compression.MixedEliminationContraction.outgoing s.graph u=[lo] → DLDS.Compression.MixedEliminationContraction.outgoing s.graph v=[ro] →
      lo.END=ro.END → _root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph u≠[] ∨ _root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph v≠[]) :
    ∃p,DLDS.Compression.Contraction.plan s.graph u v=.ok p := by
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have positive := pending_positive frame member
  have raw : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES := by
    have found := member; simp only [pending,List.mem_mergeSort,List.mem_filter] at found; exact found.1
  have freshV := (trace_selection trace (initial_frame k) (initial_selection k).1 (initial_selection k).2).1 u v raw
  obtain ⟨lk,leftKind⟩ := mue_fresh_kind trace u v member u pair.1 (by omega) freshU
  obtain ⟨rk,rightKind⟩ := mue_fresh_kind trace u v member v pair.2.1 (by omega) freshV
  obtain ⟨lo,leftOut,_,_⟩ := mue_fresh_singleton trace u pair.1 positive freshU
  obtain ⟨ro,rightOut,_,_⟩ := mue_fresh_singleton trace v pair.2.1 (by omega) freshV
  have leftAttached := mue_fresh_attached trace u pair.1 freshU lo (by rw [leftOut]; simp)
  have rightAttached := mue_fresh_attached trace v pair.2.1 freshV ro (by rw [rightOut]; simp)
  have leftLabel := mue_hyp_label trace u pair.1 lk leftKind lo (by rw [leftOut]; simp)
  have rightLabel := mue_hyp_label trace v pair.2.1 rk rightKind ro (by rw [rightOut]; simp)
  have noBoth : (lk==.hypothesis && rk==.hypothesis)=false := by
    by_cases lh : lk=.hypothesis
    · by_cases rh : rk=.hypothesis
      · subst lk; subst rk
        have lp := fresh_hyp_pure leftKind
        have rp := fresh_hyp_pure rightKind
        have keep := member
        simp only [pending,List.mem_mergeSort,List.mem_filter] at keep
        simpa [lp,rp] using keep.2
      · simp [rh]
    · simp [lh]
  have endpoint : (s.graph.NODES.contains lo.END && lo.END.LEVEL+1==u.LEVEL)=true := by
    have edge := (DLDS.Compression.Fan.outgoing_member _ _ _).mp (show lo∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph u by rw [leftOut]; simp)
    have listed := (frame.incidence.attached lo edge.1).2
    have level := frame.levels lo edge.1
    rw [edge.2] at level
    simp [listed,level]
  have heads (x : Vertex) (listed : x∈s.graph.NODES) (fresh : x.COLLAPSED=false) :
      (_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph x).all (fun a=>a.COLOURS.head?==some 0)=true := by
    apply List.all_eq_true.mpr
    intro a ha; simp [mue_arrival_heads trace x listed fresh a ha]
  have leftHeads := heads u pair.1 freshU
  have rightHeads := heads v pair.2.1 freshV
  have guard : (u != v && u.LEVEL==v.LEVEL && 0<u.LEVEL && u.FORMULA==v.FORMULA)=true := by
    simp [pair.2.2.1,pair.2.2.2.1,positive,pair.2.2.2.2]; omega
  have supplied := context lo ro leftOut rightOut
  change _root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph u=[lo] at leftOut
  change _root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph v=[ro] at rightOut
  by_cases same : lo.END=ro.END
  · have nonempty := supplied same
    have enabled : (!(_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph u).isEmpty || !(_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph v).isEmpty)=true := by
      rcases nonempty with left|right
      · simp [List.isEmpty_iff,left]
      · simp [List.isEmpty_iff,right]
    simp only [DLDS.Compression.Contraction.plan,guard,freshU,leftKind,rightKind,leftOut,rightOut,leftAttached,rightAttached,
      leftLabel,rightLabel,noBoth,endpoint,leftHeads,rightHeads,enabled,same,beq_self_eq_true,
      Bind.bind,Except.bind,Pure.pure,Except.pure,Bool.not_true,Bool.not_false,Bool.false_eq_true,
      if_false,if_true,Bool.false_and,Bool.true_and,Bool.and_false,Bool.and_true,Bool.false_or,Bool.or_false,
      List.isEmpty_cons,List.all_cons,List.all_nil]
    have ep : lo.END∈s.graph.NODES ∧ lo.END.LEVEL+1=u.LEVEL := by simpa using endpoint
    simp [←same,ep.1,ep.2]
  · simp only [DLDS.Compression.Contraction.plan,guard,freshU,leftKind,rightKind,leftOut,rightOut,leftAttached,rightAttached,
      leftLabel,rightLabel,noBoth,endpoint,leftHeads,rightHeads,beq_eq_false_iff_ne.mpr same,
      Bind.bind,Except.bind,Pure.pure,Except.pure,Bool.not_true,Bool.not_false,Bool.false_eq_true,
      if_false,if_true,Bool.false_and,Bool.true_and,Bool.and_false,Bool.and_true,Bool.false_or,Bool.or_false,
      List.isEmpty_cons,List.all_cons,List.all_nil]
    simp [same]

def FreshObstruction (s : State) (u v : Vertex) : Prop :=
  u.COLLAPSED=false ∧ ∃lo ro,DLDS.Compression.MixedEliminationContraction.outgoing s.graph u=[lo] ∧ DLDS.Compression.MixedEliminationContraction.outgoing s.graph v=[ro] ∧
    lo.END=ro.END ∧ _root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph u=[] ∧ _root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph v=[]

theorem mue_action_of_no_fresh_obstruction {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (absent : ¬FreshObstruction s u v) :
    ∃a,action .mue s u v=some a := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  cases fresh : u.COLLAPSED with
  | true => exact mue_collapsed_action trace head fresh
  | false =>
    obtain ⟨p,matched⟩ := mue_fresh_deduction trace u v member fresh (by
      intro lo ro left right same
      by_contra h
      push_neg at h
      exact absent ⟨fresh,lo,ro,left,right,same,h⟩)
    obtain ⟨a,ha,_⟩ := mue_deduction_action trace u v member p matched
    exact ⟨a,ha⟩

end DLDS.Compression.Ancestry.AncestrySchedule
