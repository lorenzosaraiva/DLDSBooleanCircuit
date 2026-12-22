import DLDS.NonHamiltonicity.RulesAlone.EarlierInputs

/-!
The incidences of fresh inputs ensure that the first eligible core pair admits an action. Each
successful action preserves the addresses, order and local conditions needed by the next pair.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction NonHamiltonicity.GraphProof
open Flow Flow.Semantic Flow.Routes

theorem bare_cone_origin {d v} (levels : _root_.DLDS.Flow.UnitLevels d) (attached : DLDS.Compression.SimpleFusion.Attached d)
    {k : Nat} (ports : Bare d k) (origins : RecordOrigins d) (fresh : v.COLLAPSED=false)
    (above : ∀x∈d.NODES,v.LEVEL<x.LEVEL → x.COLLAPSED=false)
    (a : Ancestral) (member : a∈d.PATHS) (chain : DLDS.Compression.Fan.Chain d a.END v) : a.END=v := by
  rcases chain_first chain with eq|⟨e,he,start,rest⟩
  · exact eq
  ·
    have tail := Uniform.chain_levels levels rest
    have level := levels e he
    have sourceFresh := above e.START (attached e he).1 (by omega)
    have endFresh : e.END.COLLAPSED=false := by
      by_cases eq : e.END.LEVEL=v.LEVEL
      · rw [tail.2 eq]; exact fresh
      · exact above e.END (attached e he).2 (by omega)
    rcases origins a member with flag|⟨g,hg,gstart,flag⟩
    · rw [←start,sourceFresh] at flag; contradiction
    · have eq := ((ports _ he sourceFresh).2.2 g hg (gstart.trans start.symm)).symm
      rw [←eq,endFresh] at flag
      contradiction

theorem bare_cone (s : State) (v : Vertex) (listed : v∈s.graph.NODES)
    (levels : _root_.DLDS.Flow.UnitLevels s.graph) (attached : DLDS.Compression.SimpleFusion.Attached s.graph)
    {k : Nat} (ports : Bare s.graph k) (origins : RecordOrigins s.graph) (fresh : v.COLLAPSED=false)
    (above : ∀x∈s.graph.NODES,v.LEVEL<x.LEVEL → x.COLLAPSED=false) : DLDS.Compression.Fan.pureConeB s v=true := by
  apply DLDS.Compression.SharingFamily.Preservation.and_true.mpr
  constructor
  · apply List.all_eq_true.mpr
    intro x hx
    have chain := cone_chain s.graph s.graph.NODES.length x v hx
    have level := (Uniform.chain_levels levels chain).1
    apply List.all_eq_true.mpr
    intro e he
    have prior := mem_incoming_mem_edges x s.graph he
    have endEq := mem_incoming_end_eq x s.graph he
    have edgeLevel : e.START.LEVEL=x.LEVEL+1 := by simpa only [endEq] using levels e prior
    have sourceFresh := above e.START (attached e prior).1 (by omega)
    have colour := (ports _ prior sourceFresh).1
    have path : DLDS.Compression.Fan.Chain s.graph e.START v := .step e prior (by simpa only [endEq] using chain)
    have inside := chain_mem_cone s.graph levels attached s.graph.NODES.length v listed (countAbove_lt_length s.graph listed) e.START path
    simp [inside,colour]
  · apply List.all_eq_true.mpr
    intro a ha
    by_cases eq : a.END=v
    · simp [eq]
    · have outside : a.END∉DLDS.Compression.Fan.cone s.graph s.graph.NODES.length v := by
        intro inside
        exact eq (bare_cone_origin levels attached ports origins fresh above a ha (cone_chain _ _ _ _ inside))
      simp [outside]

variable {t : ProofTree} {n k : Nat} {s : State} {u v : Vertex} {i r : Deduction} {a : Adaptive.Action s}

theorem acted_fresh (pair : EdgeMapProof.Pair s.graph u v) (hu : u.HYPOTHESIS = false)
    (hv : v.HYPOTHESIS = false) (act : rulesStep .mue s u v = .ok a) :
    v.COLLAPSED = false := by
  rcases step_source pair.ne hu hv act with ⟨_,matched⟩|⟨p,_,kinds,_⟩
  · unfold joint at matched
    cases fp : Fan.plan s u v with
    | error why => simp [fp,Except.toOption] at matched
    | ok p =>
      obtain ⟨_,_,⟨j,hj⟩,_⟩ := fan_tests fp
      cases flag : v.COLLAPSED with
      | false => rfl
      | true => simp [Contraction.freshKind,flag] at hj
  · exact kinds.fresh

theorem common_fan (hu : u ∈ s.graph.NODES) (hv : v ∈ s.graph.NODES) (guard : Matches u v)
    (flag : u.COLLAPSED = true) (fresh : v.COLLAPSED = false)
    (right : Outlet s.graph v r) (ends : Ends s.graph u) (left : outgoing s.graph u = [i])
    (eq : i.END = r.END) (nil : i.DEPENDENCY = []) (cone : Fan.pureConeB s v = true) :
    ∃ p, Fan.plan s u v = .ok p ∧ p.common = [i] := by
  obtain ⟨⟨kind,rk,_⟩,ro,ra,rh⟩ := right
  simp only [Matches,Bool.and_eq_true,bne_iff_ne,beq_iff_eq,decide_eq_true_eq] at guard
  obtain ⟨⟨⟨ne,l⟩,pos⟩,f⟩ := guard
  unfold Ends at ends
  unfold Heads at rh
  simp [left,eq,l] at ends
  rw [l] at pos
  simp [Fan.plan,hu,hv,ne,l,Nat.ne_of_gt pos,f,flag,fresh,rk,ro,ra,rh,left,ends,cone,eq,nil,
    Bind.bind,Except.bind,Pure.pure,Except.pure]

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction NonHamiltonicity.GraphProof
open Flow Flow.Semantic Flow.Routes

variable {t : ProofTree} {n k : Nat} {s : State} {u v x : Vertex} {i r : Deduction} {g : Graph}

theorem joint_ok (src : GeneratedFamily t) (past : Reach t s) (ports : BasePorts s.graph k)
    (origin : RecordOrigins s.graph) (hu : u ∈ s.graph.NODES) (hv : v ∈ s.graph.NODES)
    (guard : Matches u v) (flag : u.COLLAPSED = true) (fresh : v.COLLAPSED = false)
    (right : Outlet s.graph v r) (ends : Ends s.graph u) (left : outgoing s.graph u = [i])
    (eq : i.END = r.END) (fields : i.COLOUR = 0 ∧ i.DEPENDENCY = [])
    (high : FreshAbove s.graph v.LEVEL) :
    ∃ a, rulesStep .mue s u v = .ok a := by
  cases planResult : Contraction.plan s.graph u v with
  | ok p => exact action_of_plan hv planResult
  | error msg =>
    have wf := formed_replay src past
    have levels := domain_levels _ wf
    have cone := bare_cone s v hv levels (domain_endpoints _ wf) ports.bare origin fresh high.1
    obtain ⟨p,hp,common⟩ := common_fan hu hv guard flag fresh right ends left eq fields.2 cone
    obtain ⟨w,c,ctx,z,h,_⟩ := generated_tree_properties src
    have sup := Ancestry.fan_supported _ _ _ _ (frame_of_reach h w c past).walks levels hp
      (rewriteDeduction u v (Contraction.replacement u v) i)
    have valid : ∃ y, joint s u v = some y := by
      simp [joint,hp,Except.toOption,common,fields,sup]
    obtain ⟨y,hit⟩ := valid
    have sched : AncestrySchedule.next .mue s u v = some ("joint-common-lambda",y) := by
      simp [AncestrySchedule.next,planResult,hit]
    obtain ⟨b,hb,_⟩ := AncestrySchedule.action_exists_of_next _ _ _ _ hv _ _ sched
    have chosen := EmptyRoute.action_existing .mue s u v b (by
      rw [GuardedContraction.action_unmatched s u v msg planResult];exact hb)
    exact ⟨b,by simp [rulesStep,chosen,Option.orElse,Option.elim]⟩

theorem quiet_nil (empty : arriving g x = []) : Quiet g x := by
  intro a ha eq
  have mem : a ∈ arriving g x := List.mem_filter.mpr ⟨ha,beq_iff_eq.mpr eq⟩
  rw [empty] at mem;contradiction

theorem InputContext.either (ctx : InputContext n s.graph) (ports : BasePorts s.graph k)
    (src : GeneratedFamily t) (past : Reach t s) (pair : EdgeMapProof.Pair s.graph u v)
    (ord : Increasing s.graph) (first : FirstTwo s.graph u v) (key : Core n u.FORMULA)
    (du : u.HYPOTHESIS = false) (dv : v.HYPOTHESIS = false)
    (fu : u.COLLAPSED = false) (fv : v.COLLAPSED = false)
    (hi : i ∈ outgoing s.graph u) (hr : r ∈ outgoing s.graph v) (same : i.END = r.END) :
    arriving s.graph u ≠ [] ∨ arriving s.graph v ≠ [] := by
  by_contra! no
  have col := shared_parent ports src past pair hi hr same
  obtain ⟨mi,si⟩ := (Fan.outgoing_member _ _ _).mp hi
  obtain ⟨mr,sr⟩ := (Fan.outgoing_member _ _ _).mp hr
  have a : QuietInput n s.graph i := ⟨mi,by rwa [si],by rwa [si],by rwa [si],
    by rw [si];exact quiet_nil no.1,by rwa [same]⟩
  have d : QuietInput n s.graph r := ⟨mr,by rwa [sr,←pair.form],by rwa [sr],by rwa [sr],
    by rw [sr];exact quiet_nil no.2,col⟩
  by_cases q : i.END.FORMULA = result
  · have before := ctx.earlier _ a q
    rw [si] at before
    obtain ⟨w,hw,l,f,lt⟩ := before
    have ne : w ≠ u := by rintro rfl;omega
    exact first.1 w ((Adaptive.collision_pair _ w u hw pair.hu ne l f).resolve_right
      (fun rev => Nat.not_lt.mpr lt.le (number_lt_of_pair ord rev)))
  · have eq := ctx.rare _ a q _ d same (by rw [si,sr,pair.form])
    exact pair.ne (si.symm.trans (eq.trans sr))

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction NonHamiltonicity.GraphProof
open Flow Flow.Semantic Flow.Routes

variable {t : ProofTree} {n k : Nat} {s : State} {u v x : Vertex} {i r : Deduction} {g : Graph}

theorem plan_for_fresh_pair (guard : Matches u v) (fresh : u.COLLAPSED = false)
    (left : Outlet g u i) (right : Outlet g v r) (ends : Ends g u)
    (both : i.END = r.END → arriving g u ≠ [] ∨ arriving g v ≠ []) :
    ∃ p, Contraction.plan g u v = .ok p := by
  obtain ⟨⟨l,lk,ln⟩,lo,la,lh⟩ := left
  obtain ⟨⟨k,rk,rn⟩,ro,ra,rh⟩ := right
  unfold Matches at guard
  unfold Ends at ends
  unfold Heads at lh rh
  by_cases same : i.END = r.END
  · have context : (!(arriving g u).isEmpty || !(arriving g v).isEmpty) = true := by
      rcases both same with h|h <;> simp [h]
    simp only [Contraction.plan,guard,rk,fresh,lk,lo,ro,la,ra,ln,rn,lh,rh,context,
      same,beq_self_eq_true,Bind.bind,Except.bind,Pure.pure,Except.pure,
      Bool.not_true,Bool.not_false,Bool.false_eq_true,if_false,if_true,
      Bool.false_and,Bool.true_and,Bool.and_false,Bool.and_true,Bool.or_false,
      Bool.or_true,List.isEmpty_cons,List.all_cons,List.all_nil]
    simp [lo,same] at ends
    simp [ends]
  · simp only [Contraction.plan,guard,rk,fresh,lk,lo,ro,la,ra,ln,rn,lh,rh,
      beq_eq_false_iff_ne.mpr same,Bind.bind,Except.bind,Pure.pure,Except.pure,
      Bool.not_true,Bool.not_false,Bool.false_eq_true,if_false,if_true,
      Bool.false_and,Bool.true_and,Bool.and_false,Bool.and_true,Bool.or_false,
      List.isEmpty_cons,List.all_cons,List.all_nil]
    simp [lo] at ends
    simp [ends,same]

structure ScanInvariant (t : ProofTree) (n k : Nat) (s : State) : Prop where
  past : Reach t s
  ports : BasePorts s.graph k
  origin : RecordOrigins s.graph
  singleConsumer : SingleConsumerLabels s.graph
  ctx : InputContext n s.graph
  increasing : Increasing s.graph
  ordered : InOrder n s.graph
  addresses : ∃ a : Address (ndTreeToGraph t) s.graph, Protected n k a ∧ OrderedImages n a

theorem ScanInvariant.success (old : ScanInvariant t n k s) (sc : Scheme t n k)
    (hp : (u,v) ∈ pending .mue s.graph) (high : FreshAbove s.graph u.LEVEL)
    (first : FirstTwo s.graph u v) (key : Core n u.FORMULA) :
    ∃ a, rulesStep .mue s u v = .ok a := by
  have ports := old.ports
  have past := old.past
  obtain ⟨hu,hv,ne,lev,form⟩ := pending_pair _ _ _ _ hp
  have pair : EdgeMapProof.Pair s.graph u v := ⟨hu,ne,lev,form⟩
  obtain ⟨du,dv⟩ := no_mue_hypothesis sc.1 past hp
  have lt := sc.level past hp
  have wf := formed_replay sc.1 past
  have guard : Matches u v := by
    simp only [Matches,Bool.and_eq_true,bne_iff_ne,beq_iff_eq,decide_eq_true_eq]
    exact ⟨⟨⟨ne,lev⟩,by omega⟩,form⟩
  have fresh := old.ordered _ _ (List.mem_filter.mp (List.mem_mergeSort.mp hp)).1 (by rwa [←form])
  obtain ⟨r,right⟩ := ports.outlet sc.1 past hv dv fresh (by omega) (by rwa [← lev])
  have hr : r ∈ outgoing s.graph v := by rw [right.out];simp
  have ends := ends_of_domain wf u
  cases flag : u.COLLAPSED with
  | false =>
    obtain ⟨i,left⟩ := ports.outlet sc.1 past hu du flag lt high
    have way := old.ctx.either ports sc.1 past pair old.increasing first key du dv flag fresh
      (i:=i) (by rw [left.out];simp) hr
    obtain ⟨_,ok⟩ := plan_for_fresh_pair guard flag left right ends way
    exact action_of_plan hv ok
  | true =>
    have nonempty := out_ne sc.1 past hu (by omega)
    by_cases all : ∀ i ∈ outgoing s.graph u, i.END = r.END
    · have one := old.singleConsumer.solo _ hu flag du r.END (fun _ h e => all _ ((Fan.outgoing_member _ _ _).mpr ⟨h,e⟩))
      obtain ⟨i,out⟩ := single_out ports.edges nonempty one
      have mem : i ∈ outgoing s.graph u := by rw [out];simp
      obtain ⟨hi,si⟩ := (Fan.outgoing_member _ _ _).mp mem
      have fields := old.singleConsumer _ hu flag du r.END
        (fun _ h e => all _ ((Fan.outgoing_member _ _ _).mpr ⟨h,e⟩)) _ hi si
      exact joint_ok sc.1 past ports old.origin hu hv guard flag fresh right ends out (all _ mem)
        fields (by rwa [←lev])
    by_cases none : ∀ i ∈ outgoing s.graph u, i.END ≠ r.END
    · obtain ⟨_,ok⟩ := plan_for_collapsed_source guard flag right ends nonempty (.inl none)
      exact action_of_plan hv ok
    push_neg at all none
    obtain ⟨i,hi,diff⟩ := all
    obtain ⟨j,hj,eq⟩ := none
    have both : SharedAndSeparate s u v := by
      unfold SharedAndSeparate DistinctUses.hasSharedAndSeparateConsumers
      rw [right.out]
      exact Bool.and_eq_true_iff.mpr ⟨List.any_eq_true.mpr ⟨j,hj,beq_iff_eq.mpr eq⟩,
        List.any_eq_true.mpr ⟨i,hi,bne_iff_ne.mpr diff⟩⟩
    exact mixed_ok guard flag wf hv right nonempty both

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction NonHamiltonicity.GraphProof
open Flow Flow.Semantic Flow.Routes

variable {t : ProofTree} {n k : Nat} {s : State} {u v : Vertex} {a : Adaptive.Action s}
  {g h : Graph} {b : Shift g h}

theorem ScanInvariant.start (src : GeneratedFamily t) (labels : Labelled (ndTreeToGraph t) k) (n : Nat) :
    ScanInvariant t n k (Compression.initial t) := by
  have ports := initial_ports src labels
  have no (i : Deduction) (gap : QuietInput n (Compression.initial t).graph i) : False :=
    Bool.false_ne_true ((ndTreeToGraph_nodes_uncollapsed t _
      (encodeNDTreeAt_edges_attached t 0 1 _ gap.mem).2).symm.trans gap.flag)
  refine ⟨.start,ports.toBasePorts,fun _ h => (List.not_mem_nil h).elim,
    fun x hx f => (Bool.false_ne_true ((ndTreeToGraph_nodes_uncollapsed t x hx).symm.trans f)).elim,
    ⟨fun i a => (no i a).elim,fun i a => (no i a).elim,fun i a => (no i a).elim⟩,
    ?_,fun _ _ p _ => ports.order _ _ p,?_⟩
  · have ord : ((encodeNDTreeAt t 0 1).nodes.map Vertex.NUMBER).Pairwise (· < ·) := by
      rw [encodeNDTreeAt_node_numbers]
      exact List.pairwise_lt_range'
    simpa only [List.pairwise_map] using ord
  · obtain ⟨_,cert,guard⟩ := guarded_start t n k
    refine ⟨cert,guard,?_⟩
    intro x hx y hy _ _ _ le
    rw [cert.fixed _ hx (ndTreeToGraph_nodes_uncollapsed _ _ (cert.cover.nodes _ hx)),
        cert.fixed _ hy (ndTreeToGraph_nodes_uncollapsed _ _ (cert.cover.nodes _ hy))]
    exact le

theorem BasePorts.advance (ports : BasePorts g k) (step : MoveMap g h u v)
    (eff : Effect u v b) : BasePorts h k := by
  obtain ⟨c,cm,_⟩ := eff.mapping
  refine ⟨ports.bare.move cm,cm.fresh_templates ports.template ports.edges eff.edges,
    eff.paths,?_,eff.edges⟩
  have eq : h.NODES = (g.NODES.filter fun x => x != v).map fun x =>
      if x == u then Contraction.replacement u v else x := by
    rw [step.nodes]
    apply List.map_congr_left
    intro x hx
    have diff := bne_iff_ne.mp (List.mem_filter.mp hx).2
    simp [location_point,diff]
  rw [eq]
  exact Preservation.filtered_numbers _ _ _ _ rfl ports.numbers

theorem ScanInvariant.move (old : ScanInvariant t n k s) (sc : Scheme t n k)
    (index : Indexed n k (ndTreeToGraph t)) (mem : (u,v) ∈ pending .mue s.graph)
    (act : rulesStep .mue s u v = .ok a) (high : FreshAbove s.graph u.LEVEL)
    (low : LowEnough n s.graph u) (first : Core n u.FORMULA → FirstTwo s.graph u v) :
    ScanInvariant t n k a.next := by
  obtain ⟨hu,_,ne,lev,form⟩ := pending_pair _ _ _ _ mem
  have pair : EdgeMapProof.Pair s.graph u v := ⟨hu,ne,lev,form⟩
  have raw := (List.mem_filter.mp (List.mem_mergeSort.mp mem)).1
  have m := dispatch_map pair (dispatch sc.1 old.past mem act)
  obtain ⟨du,dv⟩ := no_mue_hypothesis sc.1 old.past mem
  obtain ⟨cert,protect,mono⟩ := old.addresses
  obtain ⟨b,eff⟩ := step_effect old.singleConsumer old.origin old.ports.heads sc old.past cert mem act high low
  have ok := eff.level.compatible sc old.past mem low protect
  obtain ⟨c,cm,rule⟩ := eff.mapping
  exact ⟨old.past.move mem act,old.ports.advance m eff,eff.origins,
    old.singleConsumer.move (formed_replay sc.1 old.past) high old.ports.numbers pair cm rule,
    old.ctx.move sc index old.past old.ports old.increasing (acted_fresh pair du dv act) cert mono mem eff,
    old.increasing.move m,old.ordered.move m pair first,_,protect.advance sc old.past mem eff.level ok,
    mono.move raw old.increasing first eff.level.loc ok⟩

end DLDS.NonHamiltonicity.RulesAlone
