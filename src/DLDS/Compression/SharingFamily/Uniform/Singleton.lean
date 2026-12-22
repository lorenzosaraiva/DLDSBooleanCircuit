import DLDS.Compression.SharingFamily.Uniform.Cone
import DLDS.Compression.SharingFamily.Uniform.Frontier
import DLDS.Compression.SharingFamily.Uniform.Simple

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

def SingletonLambda (d : Graph) : Prop := ∀x∈d.NODES,x.COLLAPSED=true →
  ∀e,DLDS.Compression.MixedEliminationContraction.outgoing d x=[e] → e.COLOUR=0 ∧ e.DEPENDENCY=[]

theorem deduction_fields (e f : Deduction) (start : e.START=f.START) (finish : e.END=f.END)
    (colour : e.COLOUR=f.COLOUR) (label : e.DEPENDENCY=f.DEPENDENCY) : e=f := by
  cases e; cases f; simp_all

/-- original collapsed sources lie below the current frontier. Consequently
their outgoing deductions are unchanged, including complete labels. -/
theorem collapse_prior_out_fixed {k : Nat} {s : State} {target : Graph} {u v : Vertex} {change : Deduction→Deduction}
    (mapping : CollapseMap s.graph target u v (DLDS.Compression.Contraction.replacement u v) (location u v) change)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (same : u.LEVEL=v.LEVEL) (x : Vertex)
    (below : x.LEVEL≤u.LEVEL) (xu : x≠u) (xv : x≠v)
    (xFresh : x≠DLDS.Compression.Contraction.replacement u v)
    (e : Deduction) (he : e∈s.graph.EDGES) (source : e.START=x) : change e=e := by
  have fixed := DLDS.Compression.SimpleFusion.endpoint_other u v x xu xv
  have level := frame.levels e he
  rw [source] at level
  have endFixed : location u v e.END=e.END := by
    apply DLDS.Compression.SimpleFusion.endpoint_other
    · intro eq; rw [eq] at level; omega
    · intro eq; rw [eq] at level; omega
  have ordinary := mapping.ordinary e (by rw [source,fixed]; exact xFresh)
  exact deduction_fields _ _ (by rw [mapping.start,source,fixed]) (by rw [mapping.finish,endFixed]) ordinary.1 ordinary.2

theorem singleton_lambda_transport {k : Nat} {s : State} {target : Graph} {u v : Vertex} {change : Deduction→Deduction}
    (mapping : CollapseMap s.graph target u v (DLDS.Compression.Contraction.replacement u v) (location u v) change)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (frontier : OrderedFrontier s.graph) (before : SingletonLambda s.graph)
    (nodup : s.graph.EDGES.Nodup) (member : (u,v)∈pending .mue s.graph)
    (updated : ∀e,DLDS.Compression.MixedEliminationContraction.outgoing target (DLDS.Compression.Contraction.replacement u v)=[e] → e.COLOUR=0 ∧ e.DEPENDENCY=[]) :
    SingletonLambda target := by
  have pair := pending_pair .mue s.graph u v member
  intro x hx collapsed e singleton
  by_cases isUpdated : x=DLDS.Compression.Contraction.replacement u v
  · exact updated e (isUpdated ▸ singleton)
  · obtain ⟨prior,ho,eq⟩ := mapping.nodes x hx
    have fixed : prior=x := (mapping.fixed (by simpa [eq] using isUpdated)).symm.trans eq
    subst prior
    have xu : x≠u := by intro h; exact isUpdated (by simpa [h,mapping.left] using eq.symm)
    have xv : x≠v := by intro h; exact isUpdated (by simpa [h,mapping.right] using eq.symm)
    have below := frontier x ho collapsed (u,v) member
    have unchanged := collapse_prior_out_fixed mapping frame pair.2.2.2.1 x below xu xv isUpdated
    have edge : e∈target.EDGES ∧ e.START=x := by
      apply (DLDS.Compression.Fan.outgoing_member _ _ _).mp
      rw [singleton]; simp
    obtain ⟨prior,priorMember,moved⟩ := mapping.edges e edge.1
    have source : prior.START=x := by
      have mapped : location u v prior.START=x := by rw [←mapping.start,moved,edge.2]
      exact (mapping.fixed (by simpa [mapped] using isUpdated)).symm.trans mapped
    have priorEq : prior=e := (unchanged prior priorMember source).symm.trans moved
    have priorPresent : e∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph x := by
      rw [←priorEq]
      exact (DLDS.Compression.Fan.outgoing_member _ _ _).mpr ⟨priorMember,source⟩
    have one : DLDS.Compression.MixedEliminationContraction.outgoing s.graph x=[e] := by
      apply List.perm_singleton.mp
      apply (List.perm_ext_iff_of_nodup (nodup.filter _) (by simp)).mpr
      intro f
      constructor
      · intro hf
        have priorEdge := (DLDS.Compression.Fan.outgoing_member _ _ _).mp hf
        have literal := unchanged f priorEdge.1 priorEdge.2
        have present : f∈DLDS.Compression.MixedEliminationContraction.outgoing target x := (DLDS.Compression.Fan.outgoing_member _ _ _).mpr
          ⟨literal ▸ mapping.member f priorEdge.1,priorEdge.2⟩
        simpa only [singleton] using present
      · intro hf; simpa only [List.mem_singleton.mp hf] using priorPresent
    exact before x ho collapsed e one

theorem deduction_fresh_singleton {k} (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (e : Deduction) (singleton : DLDS.Compression.MixedEliminationContraction.outgoing (deduction s u v p).graph (DLDS.Compression.Contraction.replacement u v)=[e]) :
    e.COLOUR=0 ∧ e.DEPENDENCY=[] := by
  have boundary := DLDS.Flow.Fusion.matched_boundary _ _ _ _ matched
  have mapping := deduction_collapse s u v p matched
  have leftNonempty : p.leftOutgoing≠[] := by
    rw [boundary.outgoingLeft]
    exact outgoing_exists frame u hu (DLDS.Flow.Fusion.matched_pair _ _ _ _ matched).2.2.1
  obtain ⟨left,leftMember⟩ := List.exists_mem_of_ne_nil p.leftOutgoing leftNonempty
  have leftEdge : left∈s.graph.EDGES ∧ left.START=u := by
    rw [boundary.outgoingLeft] at leftMember
    exact (DLDS.Compression.Fan.outgoing_member _ _ _).mp leftMember
  have rightEdge : p.rightOutgoing∈s.graph.EDGES ∧ p.rightOutgoing.START=v := by
    apply (DLDS.Compression.Fan.outgoing_member _ _ _).mp
    change p.rightOutgoing∈_root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph v
    rw [boundary.outgoingRight]; simp
  have output (prior : Deduction) (listed : prior∈s.graph.EDGES) (selected : prior.START=u ∨ prior.START=v) : transportDeduction u v p prior=e := by
    have member : transportDeduction u v p prior∈DLDS.Compression.MixedEliminationContraction.outgoing (deduction s u v p).graph (DLDS.Compression.Contraction.replacement u v) := by
      apply (DLDS.Compression.Fan.outgoing_member _ _ _).mpr
      refine ⟨mapping.member prior listed,?_⟩
      rw [mapping.start]
      rcases selected with eq|eq <;> simp [eq,location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]
    simpa only [singleton,List.mem_singleton] using member
  have leftEq := output left leftEdge.1 (Or.inl leftEdge.2)
  have rightEq := output p.rightOutgoing rightEdge.1 (Or.inr rightEdge.2)
  have endEq : left.END=p.rightOutgoing.END := by
    have equal := congrArg Deduction.END (leftEq.trans rightEq.symm)
    change location u v left.END=location u v p.rightOutgoing.END at equal
    have levelLeft := frame.levels left leftEdge.1
    have levelRight := frame.levels p.rightOutgoing rightEdge.1
    rw [leftEdge.2] at levelLeft
    rw [rightEdge.2] at levelRight
    have le : location u v left.END=left.END := DLDS.Compression.SimpleFusion.endpoint_other u v left.END
      (by intro eq; rw [eq] at levelLeft; omega) (by intro eq; rw [eq] at levelLeft; have same:=boundary.sameLevel; omega)
    have re : location u v p.rightOutgoing.END=p.rightOutgoing.END := DLDS.Compression.SimpleFusion.endpoint_other u v p.rightOutgoing.END
      (by intro eq; rw [eq] at levelRight; have same:=boundary.sameLevel; omega) (by intro eq; rw [eq] at levelRight; omega)
    simpa only [le,re] using equal
  have common : p.edgeCase=true := by
    rcases deduction_separation s.graph u v p matched with common|separate
    · exact common
    · have ne := List.all_eq_true.mp separate left leftMember
      simp [endEq] at ne
  rw [←leftEq]
  simp [transportDeduction,transportUse,leftEdge.2,common]

theorem joint_fresh_singleton (s : State) (u v : Vertex) (z : State) (chosen : joint s u v=some z)
    (e : Deduction) (singleton : DLDS.Compression.MixedEliminationContraction.outgoing z.graph (DLDS.Compression.Contraction.replacement u v)=[e]) : e.COLOUR=0 ∧ e.DEPENDENCY=[] := by
  unfold joint at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption,Bind.bind,Option.bind] at chosen
    cases hc : p.common with
    | nil => simp [hc] at chosen
    | cons common rest =>
      simp only [hc] at chosen
      split at chosen
      · contradiction
      · split at chosen
        · cases chosen
          let selected := _root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common
          have geometry := common_geometry s u v p hp common rest hc
          have present : DLDS.Compression.JointRecolour.edgeMap selected selected∈DLDS.Compression.MixedEliminationContraction.outgoing
              (DLDS.Compression.JointRecolour.apply (DLDS.Compression.Fan.applyPlan s u v p) selected).graph (DLDS.Compression.Contraction.replacement u v) := by
            apply (DLDS.Compression.Fan.outgoing_member _ _ _).mpr
            constructor
            · exact List.mem_eraseDups.mpr (List.mem_map.mpr ⟨selected,geometry.1,rfl⟩)
            · simp [selected,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,common_source s u v p hp common (by rw [hc]; simp),location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]
          change DLDS.Compression.MixedEliminationContraction.outgoing (DLDS.Compression.JointRecolour.apply (DLDS.Compression.Fan.applyPlan s u v p) selected).graph
            (DLDS.Compression.Contraction.replacement u v)=[e] at singleton
          have equal : DLDS.Compression.JointRecolour.edgeMap selected selected=e := by rw [singleton] at present; exact List.mem_singleton.mp present
          rw [←equal]
          simp [DLDS.Compression.JointRecolour.edgeMap]
        · contradiction

end DLDS.Compression.Ancestry.Uniform
