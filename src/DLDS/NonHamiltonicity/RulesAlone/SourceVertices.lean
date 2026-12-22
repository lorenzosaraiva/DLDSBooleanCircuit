import DLDS.NonHamiltonicity.RulesAlone.FormulaRoles

/-!
The selected plan determines which source vertices survive. The priority of a shared consumer
ensures that each remaining source has the required hypothesis or incoming edge.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.SharingFamily Compression.Ancestry
open Compression.Ancestry.Uniform Compression.MixedEliminationContraction
open Flow

structure Sources (d : Graph) : Prop where
  covered : InputCovered d
  pure : PureSources d
  anchors : Anchored d

variable {s z : State} {u v : Vertex} {d : Graph} {p : Contraction.Plan} {t : ProofTree}
  {ph : Phase} {a : Adaptive.Action s}

theorem fresh_plan (h : Contraction.plan d u v = .ok p) : v.COLLAPSED = false := by
  cases flag : v.COLLAPSED with
  | false => rfl
  | true =>
    have recognized := (Flow.Fusion.matched_boundary _ _ _ _ h).rightKind
    simp [Contraction.freshKind,flag] at recognized

theorem fresh_marked (h : EmptyRoute.plan d u v = .ok p) : v.COLLAPSED = false := by
  cases hm : Contraction.plan (EmptyRoute.mark d) u v with
  | error msg => simp [EmptyRoute.plan,hm,Except.map] at h
  | ok q => exact fresh_plan hm

theorem fresh_matching (matcher : Graph → Vertex → Vertex → Except String Contraction.Plan)
    (ok : ∀ {g x y q}, matcher g x y = .ok q → y.COLLAPSED = false)
    (h : DistinctUses.distinctPlanUsing matcher d u v = .ok p) : v.COLLAPSED = false := by
  unfold DistinctUses.distinctPlanUsing at h
  split at h <;> try contradiction
  simp only [Bind.bind,Except.bind] at h
  split at h <;> try contradiction
  exact ok (by assumption)

theorem fresh_separate (h : DistinctUses.distinctPlan d u v = .ok p) : v.COLLAPSED = false := by
  unfold DistinctUses.distinctPlan at h
  split at h
  · rename_i q hq
    exact fresh_matching _ (fun e => fresh_plan e) hq
  · exact fresh_matching _ (fun e => fresh_marked e) h

theorem shared (h : DistinctUses.plan s u v = .ok z) :
    DistinctUses.hasSharedAndSeparateConsumers s.graph u v = true := by
  cases hs : DistinctUses.hasSharedAndSeparateConsumers s.graph u v
  · simp [DistinctUses.plan,hs,Bind.bind,Except.bind] at h
  · rfl

theorem fan_left (src : Sources s.graph) (hu : u ∈ s.graph.NODES)
    (pu : pureHyp s.graph u = true) (planResult : DistinctUses.plan s u v = .ok z) :
    u.COLLAPSED = true := by
  have both := shared planResult
  unfold DistinctUses.hasSharedAndSeparateConsumers at both
  split at both <;> try contradiction
  obtain ⟨same,diff⟩ := Bool.and_eq_true_iff.mp both
  obtain ⟨e,he,eq⟩ := List.any_eq_true.mp same
  obtain ⟨b,hb,ne⟩ := List.any_eq_true.mp diff
  obtain ⟨me,se⟩ := (Fan.outgoing_member _ _ _).mp he
  obtain ⟨mb,sb⟩ := (Fan.outgoing_member _ _ _).mp hb
  cases flag : u.COLLAPSED with
  | true => rfl
  | false =>
    have h := (src.pure _ hu pu).2 flag _ me _ mb se sb
    rw [h] at eq
    exact False.elim (bne_iff_ne.mp ne (beq_iff_eq.mp eq))

theorem pure_priority (src : Sources s.graph) (formed : WellFormed s.graph)
    (real : Realized s.graph) (pair : (u,v) ∈ pending .mde s.graph)
    (pu : pureHyp s.graph u = true) (pv : pureHyp s.graph v = true)
    (planResult : DistinctUses.plan s u v = .ok z) :
    ∃ act, AncestrySchedule.action .mde s u v = some act := by
  obtain ⟨hu,hv,ne,lev,form⟩ := pending_pair _ _ _ _ pair
  obtain ⟨p,hp,_⟩ := ContractionScan.separate_writer planResult
  have rv := (EdgeMapProof.separate ne hp).right
  have fresh := fresh_separate hp
  have fan := fan_left src hu pu planResult
  have levels := domain_levels _ formed
  have attached := domain_endpoints _ formed
  have ord (x) (hx : x ∈ s.graph.NODES) (pure : pureHyp s.graph x = true)
      (e) (he : e ∈ outgoing s.graph x) : ordinaryHypothesisEdge s.graph x e = true := by
    obtain ⟨mem,eq⟩ := (Fan.outgoing_member _ _ _).mp he
    have fields := (src.pure _ hx pure).1 _ mem eq
    have rise := levels _ mem
    rw [eq] at rise
    simp [ordinaryHypothesisEdge,fields.1,fields.2,(attached _ mem).2,rise]
  have arr (x) (hx : x ∈ s.graph.NODES) (pure : pureHyp s.graph x = true) :=
    pure_arrivals s.graph x levels real src.anchors attached pure
      (fun e he => by
        obtain ⟨mem,eq⟩ := (Fan.outgoing_member _ _ _).mp he
        exact ((src.pure _ hx pure).1 _ mem eq).1)
  have rvMem : p.rightOutgoing ∈ outgoing s.graph v := by rw [rv]; simp
  obtain ⟨rm,rs⟩ := (Fan.outgoing_member _ _ _).mp rvMem
  have pos : 0 < u.LEVEL := by have h := levels _ rm; rw [rs] at h; omega
  have available : ∃ name y, AncestrySchedule.next .mde s u v = some (name,y) := by
    cases old : applyPair s.graph u v with
    | some out =>
      obtain ⟨tag,g⟩ := out
      exact ⟨reprStr tag++"+retained-addresses",mdeState s u v g,by simp only [AncestrySchedule.next,SharingFamily.next,old]⟩
    | none =>
      cases lu : outgoing s.graph u with
      | nil =>
        have h := shared planResult
        simp [DistinctUses.hasSharedAndSeparateConsumers,rv,lu] at h
      | cons e es =>
        have all : (e::es).all (ordinaryHypothesisEdge s.graph u) = true :=
          lu ▸ List.all_eq_true.mpr (ord u hu pu)
        have ready : mdeExtended s u v =
            some (mdeState s u v (rewrite s.graph u v e p.rightOutgoing)) := by
          have off := no_pure_anchors s.graph src.anchors u v pu pv
          have l := arr u hu pu
          have r := arr v hv pv
          have chk := ord v hv pv _ rvMem
          simp only [mdeExtended,bne_iff_ne.mpr ne,beq_iff_eq.mpr form,
            beq_iff_eq.mpr lev,decide_eq_true pos,pu,pv,fresh,fan,lu,rv,all,chk,off,
            r,l,Bool.not_false,Bool.not_true,Bool.and_self,Bool.true_or,
            Bool.false_eq_true,if_false]
        exact ⟨"MDE-exhausted-or-fan+retained-addresses",mdeState s u v (rewrite s.graph u v e p.rightOutgoing),by simp only [AncestrySchedule.next,SharingFamily.next,old,ready,Option.map_some]⟩
  obtain ⟨name,y,hy⟩ := available
  obtain ⟨act,ha,_⟩ := AncestrySchedule.action_exists_of_next .mde s u v hv name y hy
  exact ⟨act,ha⟩

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.SharingFamily Compression.Ancestry
open Compression.Ancestry.Uniform Compression.MixedEliminationContraction
open Flow

variable {s z : State} {u v : Vertex} {d : Graph} {p : Contraction.Plan} {t : ProofTree}
  {ph : Phase} {a : Adaptive.Action s}

theorem plan_map (pair : EdgeMapProof.Pair d u v) (b : EdgeMapProof.Boundary d u v p) :
    CollapseMap d (deductionGraph d u v p) u v (Contraction.replacement u v)
      (location u v) (transportDeduction u v p) := by
  refine ⟨movement pair b,location_point u v,
    fun x hx => filtered_preimage d.NODES u v _ _ (location_point u v) x hx,?_,
    Flow.Fusion.mapped_hypothesis _ _,location_formula _ _ pair.form,rfl,?_⟩
  · intro e he
    have r : p.rightOutgoing ∈ outgoing d v := by rw [b.right]; simp
    obtain ⟨mr,sr⟩ := (Fan.outgoing_member _ _ _).mp r
    have ne := pair.ne.symm
    simp only [deductionGraph,Contraction.rewrite,List.mem_eraseDups,List.mem_map,List.mem_append] at he
    obtain ⟨raw,kept|added,rfl⟩ := he
    · obtain ⟨mem,no⟩ := List.mem_filter.mp kept
      simp only [Bool.and_eq_true,bne_iff_ne] at no
      exact ⟨_,mem,by simp [transportDeduction,transportUse,no.1,no.2,rewriteDeduction,location]⟩
    · split at added
      · rename_i mode
        obtain rfl := List.mem_singleton.mp added
        rw [EdgeMapProof.headEq b mode]
        exact ⟨_,mr,by simp [transportDeduction,transportUse,mode,sr,ne,rewriteDeduction,
           location,replaceEndpoint]⟩
      · rename_i mode
        rcases List.mem_append.mp added with left|right
        · obtain ⟨i,hi,rfl⟩ := List.mem_map.mp left
          rw [b.left] at hi
          obtain ⟨mem,start⟩ := (Fan.outgoing_member _ _ _).mp hi
          refine ⟨_,mem,?_⟩
          simp [transportDeduction,transportUse,mode,start,rewriteDeduction,location,replaceEndpoint]
        · obtain rfl := List.mem_singleton.mp right
          exact ⟨_,mr,by simp [transportDeduction,transportUse,mode,sr,ne,rewriteDeduction,location,replaceEndpoint]⟩
  · intro e diff
    have left : e.START ≠ u := by intro eq; exact diff (by rw [eq,EdgeMapProof.atLeft])
    have right : e.START ≠ v := by intro eq; exact diff (by rw [eq,EdgeMapProof.atRight])
    simp [transportDeduction,transportUse,left,right]

theorem plan_anchor (pair : EdgeMapProof.Pair s.graph u v) (b : EdgeMapProof.Boundary s.graph u v p)
    (prior : Anchored s.graph) : Anchored (deduction s u v p).graph := by
  have mapping := movement pair b
  intro r hr
  simp only [deduction,deductionGraph,List.mem_eraseDups,records,List.mem_append] at hr
  rcases hr with (kept|left)|right
  · obtain ⟨i,hi,member⟩ := List.mem_flatMap.mp kept
    exact carry_anchor mapping (prior i (List.mem_filter.mp hi).1) r member
  · exact side_anchor mapping prior u p.leftKind r left
  · exact side_anchor mapping prior v p.rightKind r right

theorem source_step (h : Sources s.graph) (wf : WellFormed s.graph) (real : Realized s.graph)
    (mem : (u,v) ∈ pending ph s.graph) (act : rulesStep ph s u v = .ok a) :
    Sources a.next.graph := by
  obtain ⟨hu,hv,ne,lev,form⟩ := pending_pair _ _ _ _ mem
  have pair : EdgeMapProof.Pair s.graph u v := ⟨hu,ne,lev,form⟩
  have scheduled (ok : AncestrySchedule.action ph s u v = some a) : Sources a.next.graph := by
    have anch := AncestrySchedule.action_anchored _ _ _ _ _ h.anchors ok
    unfold AncestrySchedule.action at ok
    cases q : AncestrySchedule.next ph s u v with
    | none => simp [q] at ok
    | some out =>
      obtain ⟨name,y⟩ := out
      simp only [q,Bind.bind,Option.bind] at ok
      split at ok
      · cases ok
        have src := AncestrySchedule.next_sources _ _ _ _ _ _ h.covered h.pure (domain_endpoints _ wf) mem q
        exact ⟨src.1,src.2,anch⟩
      · contradiction
  by_cases both : pureHyp s.graph u = true ∧ pureHyp s.graph v = true
  · apply scheduled
    cases ph with
    | mue => exact (mue_pair_eligible _ _ _ mem both).elim
    | mde =>
      cases sched : AncestrySchedule.action .mde s u v with
      | some y =>
        have yes : EmptyRoute.action .mde s u v = some y := by simp [EmptyRoute.action,GuardedContraction.action,sched]
        have eq : y = a := by simpa [rulesStep,yes,Option.orElse,Option.elim] using act
        rw [eq]
      | none =>
        have no : EmptyRoute.action .mde s u v = none := by simp [EmptyRoute.action,GuardedContraction.action,sched]
        have planResult := (rules_origin act).resolve_left (by simp [no])
        obtain ⟨y,yes⟩ := pure_priority h wf real mem both.1 both.2 planResult
        rw [sched] at yes; contradiction
  · rcases origin pair act with ok|⟨q,b,eq⟩
    · exact scheduled ok
    · rw [eq]
      have m := plan_map pair b
      exact ⟨m.input_covered h.covered,m.mue_sources h.covered h.pure (domain_endpoints _ wf)
        hu hv both,plan_anchor pair b h.anchors⟩

theorem family_sources (src : GeneratedFamily t) (r : Reach t s) : Sources s.graph := by
  obtain ⟨wf,cl,ctx,b,eq,_⟩ := generated_tree_properties src
  induction r with
  | start => exact ⟨input_covered_tree t wf,pure_sources_tree t wf,fun _ h => (List.not_mem_nil h).elim⟩
  | move prior mem act ih =>
    have f := frame_of_reach eq wf cl prior
    exact source_step ih (f.formed wf cl) f.walks mem act

end DLDS.NonHamiltonicity.RulesAlone
