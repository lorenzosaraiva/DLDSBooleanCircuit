import DLDS.NonHamiltonicity.RulesAlone.DeductionPlans

/-!
The fan of a joint action records the selected path and transports the other paths through the
change of color. The rule name distinguishes joint actions from the deduction plans.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.SharingFamily.Preservation Compression.MixedEliminationContraction
open Flow Flow.Routes

variable {g : Graph} {x z u v : Vertex} {s : State} {es : List Deduction} {p : Fan.Plan}

theorem Along.recoloured (w : Along g x es z) (e : Deduction) :
    colours (es.map (JointRecolour.edgeMap e)) ∈ JointRecolour.images g e x (colours es) z := by
  induction w with
  | stop x => simp [JointRecolour.images,colours]
  | @step i is y mem _ ih =>
    change _ ∈ JointRecolour.images _ _ _ (i.COLOUR :: colours is) y
    rw [JointRecolour.images]
    exact List.mem_flatMap.mpr ⟨i,List.mem_filter.mpr ⟨mem,by simp⟩,
      List.mem_map.mpr ⟨_,ih,rfl⟩⟩

theorem recolour_map (g : Graph) (e : Deduction) :
    EdgeMap g (JointRecolour.graph g e) id (JointRecolour.edgeMap e) :=
  ⟨fun i hi => List.mem_eraseDups.mpr (List.mem_map.mpr ⟨i,hi,rfl⟩),
    JointRecolour.edgeMap_start e,JointRecolour.edgeMap_end e⟩

theorem Recorded.recolour (w : Recorded g x es) (e : Deduction) :
    Recorded (JointRecolour.graph g e) x (es.map (JointRecolour.edgeMap e)) := by
  obtain ⟨z,walk,mem⟩ := w
  exact ⟨_,walk.map (recolour_map g e),List.mem_eraseDups.mpr (List.mem_flatMap.mpr
    ⟨_,mem,List.mem_map.mpr ⟨_,walk.recoloured e,rfl⟩⟩)⟩

theorem Along.avoids (w : Along g x es z) (hu : p.freshUse.START = v)
    (avoid : ¬Fan.Chain g x v) (u : Vertex) :
    colours (es.map (fanEdge u v p)) = colours es := by
  induction w with
  | stop x => rfl
  | @step e es y he _ ih =>
    have diff : e ≠ p.freshUse := by
      intro eq
      apply avoid
      rw [eq,hu]
      exact .refl _
    have tail := ih (fun h => avoid (.step e he h))
    change (fanEdge u v p e).COLOUR :: colours (es.map _) = e.COLOUR :: colours es
    rw [tail]
    simp [fanEdge,diff,rewriteDeduction]

theorem fan_record (hp : Fan.plan s u v = .ok p) (levels : UnitLevels s.graph)
    (r : Recorded s.graph x es) :
    Recorded (Fan.applyPlan s u v p).graph (location u v x) (es.map (fanEdge u v p)) := by
  obtain ⟨y,w,mem⟩ := r
  have b := Fan.plan_presentation s u v p hp
  have checks := Fan.plan_checks s u v p hp
  have fresh := (Fan.outgoing_member s.graph v p.freshUse).mp (by rw [b.fresh];simp)
  refine ⟨_,w.map (fan_mapping _ _ _ _ b),?_⟩
  simp only [Fan.applyPlan,Fan.graph,List.mem_eraseDups]
  apply List.mem_map.mpr
  by_cases isV : x = v
  · subst x
    have arr : Ancestral.path y v (colours es) ∈ arriving s.graph v :=
      List.mem_filter.mpr ⟨mem,by simp⟩
    have ne := checks.2.2.2.2.1 _ arr
    have moved : Ancestral.path y v (p.channel :: (colours es).tail) ∈ Fan.records s.graph v p :=
      List.mem_append_left _ (List.mem_append_right _ (List.mem_map.mpr ⟨_,arr,rfl⟩))
    refine ⟨_,moved,?_⟩
    cases w with
    | stop => exact (ne rfl).elim
    | @step i is z hi tail =>
      have eq : i = p.freshUse := by
        have out := (Fan.outgoing_member s.graph i.START i).mpr ⟨hi,rfl⟩
        rw [b.fresh] at out
        exact List.mem_singleton.mp out
      have low : ¬Fan.Chain s.graph i.END i.START := by
        intro chain
        have bound := chain_levels levels chain
        have ht := levels i hi
        omega
      have word := tail.avoids (p:=p) (eq ▸ fresh.2) low u
      change Ancestral.path (location u i.START y) (location u i.START i.START) (p.channel :: colours is) =
        Ancestral.path _ _ ((fanEdge u i.START p i).COLOUR :: colours (is.map (fanEdge u i.START p)))
      rw [word]
      simp [fanEdge,eq]
  · have avoid : ¬ Fan.Chain s.graph x v := fun reach =>
      isV (Fan.no_transit_ancestry s v checks.2.2.2.1 _ mem reach)
    rw [w.avoids fresh.2 avoid]
    exact ⟨Ancestral.path y x (colours es),List.mem_append_left _ (List.mem_append_left _
      (List.mem_filter.mpr ⟨mem,by simp [isV]⟩)),rfl⟩

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.SharingFamily.Preservation Compression.MixedEliminationContraction
open Flow Flow.Routes

variable {s y : State} {u v x : Vertex} {p : Fan.Plan} {e : Deduction} {es : List Deduction}

theorem joint_quiet (sel : Deduction) (quiet : Quiet s.graph x)
    (fresh : (location u v x).COLLAPSED = false) :
    Quiet (JointRecolour.apply (Fan.applyPlan s u v p) sel).graph (location u v x) := by
  intro r hr hit
  simp only [JointRecolour.apply,JointRecolour.graph,List.mem_eraseDups,JointRecolour.records,
    List.mem_flatMap,List.mem_map] at hr
  obtain ⟨a,ha,_,_,rfl⟩ := hr
  change a.END = location u v x at hit
  simp only [Fan.applyPlan,Fan.graph,List.mem_eraseDups,List.mem_map,Fan.records,List.mem_append] at ha
  obtain ⟨b,(keep|moved)|direct,rfl⟩ := ha
  · exact quiet _ (List.mem_filter.mp keep).1 (loc_inj fresh hit)
  · obtain ⟨_,_,rfl⟩ := moved
    change location u v v = location u v x at hit
    rw [← hit,EdgeMapProof.atRight] at fresh
    contradiction
  · obtain rfl := List.mem_singleton.mp direct
    change location u v v = location u v x at hit
    rw [← hit,EdgeMapProof.atRight] at fresh
    contradiction

abbrev jointEdge (u v : Vertex) (p : Fan.Plan) (e : Deduction) :=
  JointRecolour.edgeMap (rewriteDeduction u v (Contraction.replacement u v) e) ∘ fanEdge u v p

theorem joint_use (b : Fan.Presentation s.graph u v p) (head : p.common = e :: es) (i : Deduction) :
    ((jointEdge u v p e i).COLOUR = 0 ∧ (jointEdge u v p e i).DEPENDENCY = []) ∨
    ((jointEdge u v p e i).COLOUR = i.COLOUR ∧ (jointEdge u v p e i).DEPENDENCY = i.DEPENDENCY) := by
  by_cases eq : i = p.freshUse
  · subst i
    exact .inl (by simp [jointEdge,EdgeMapProof.freshSelected b head,JointRecolour.edgeMap])
  · simp only [jointEdge,Function.comp_apply,JointRecolour.edgeMap]
    split
    · exact .inl ⟨rfl,rfl⟩
    · exact .inr (by simp [fanEdge,eq,rewriteDeduction])

def fan_shift (pair : EdgeMapProof.Pair s.graph u v) (levels : UnitLevels s.graph)
    (hp : Fan.plan s u v = .ok p) (head : p.common = e :: es) :
    Shift s.graph (JointRecolour.apply (Fan.applyPlan s u v p)
      (rewriteDeduction u v (Contraction.replacement u v) e)).graph := by
  have b := Fan.plan_presentation s u v p hp
  have m := fan_mapping s u v p b
  let sel := rewriteDeduction u v (Contraction.replacement u v) e
  have z (i : Deduction) (zero : i.COLOUR = 0) : (jointEdge u v p e i).COLOUR = 0 :=
    (joint_use b head i).elim And.left (fun a => a.1.trans zero)
  refine ⟨location u v,jointEdge u v p e,fun _ => False,EdgeMapProof.fan_cover pair b head,
    ⟨fun i hi => (recolour_map _ sel).member _ (m.member _ hi),
    fun i => (JointRecolour.edgeMap_start ..).trans (m.start i),
    fun i => (JointRecolour.edgeMap_end ..).trans (m.finish i)⟩,
    fun i _ => (joint_use b head i).imp And.right And.right,
    fun _ h => loc_fixed h,fun _ h => h.elim,fun _ h => h.elim,fun _ _ h => h.elim,
    fun _ _ h => h.elim,?_,?_,fun _ _ _ _ _ h => h.elim⟩
  · intro i _ _ _ hz prior
    refine ⟨z i hz,?_⟩
    cases fresh : (location u v i.START).COLLAPSED with
    | true => exact .inl rfl
    | false =>
      have old : i.START.COLLAPSED = false := by rwa [loc_fixed fresh] at fresh
      exact .inr (joint_quiet sel (prior.resolve_left (by simp [old])) fresh)
  · intro x route _ r
    have hit := (fan_record hp levels r).recolour sel
    rw [List.map_map] at hit
    exact hit

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.Contraction
open Flow

def commonNames : List String := ["Re2EE","Re2IE","Re2EI","Re2II","Re3XE","Re3XI"]

def channelNames : List String :=
  ["R0EE","R0IE","R0EI","R0II","R1XE","R1XI","Rv2EE","Rv2IE","Rv2EI",
    "Rv2II","Rv3XE","Rv3XI","separate-use"]

def InClass (ks : List String) (name : String) : Prop := name ∈ ks.flatMap expansions

def Classifies (p : Contraction.Plan) (name : String) : Prop :=
  InClass channelNames name ∨ (p.edgeCase = true ∧ InClass commonNames name)

variable {g : Graph} {u v : Vertex} {p : Contraction.Plan} {t : ProofTree}
  {s : State} {a : Adaptive.Action s}

theorem which_plan (matched : Contraction.plan g u v = .ok p)
    (hu : u.HYPOTHESIS = false) (hv : v.HYPOTHESIS = false) :
    p.ruleName ∈ channelNames ∨ (p.edgeCase = true ∧ p.ruleName ∈ commonNames) := by
  have m := Flow.Fusion.matched_boundary _ _ _ _ matched
  have right := derived_kind m.rightKind hv
  have left := m.leftKind
  have typ := slot matched
  unfold Plan.ruleName
  cases flag : u.COLLAPSED
  · simp only [flag,Bool.false_eq_true,if_false] at left typ
    rcases derived_kind left hu with li|li <;> rcases right with ri|ri <;>
      rcases typ with n|n <;> rw [li,ri,n] <;> cases ce : p.edgeCase <;>
        decide +kernel
  · simp only [flag,if_true] at left typ
    rcases right with ri|ri <;> rcases typ with n|n <;>
      rw [left,ri,n] <;> cases ce : p.edgeCase <;>
        decide +kernel

theorem named_plan (h : Contraction.plan g u v = .ok p)
    (hu : u.HYPOTHESIS = false) (hv : v.HYPOTHESIS = false) {name : String}
    (tag : Tagged p.ruleName name) : Classifies p name := by
  rcases which_plan h hu hv with k|⟨k,e⟩
  · exact .inl (List.mem_flatMap.mpr ⟨_,k,includes_tag tag⟩)
  · exact .inr ⟨k,List.mem_flatMap.mpr ⟨_,e,includes_tag tag⟩⟩

def Dispatch (s : State) (u v : Vertex) (a : Adaptive.Action s) : Prop :=
  (joint s u v = some a.next ∧ a.name = "joint-common-lambda") ∨
  ∃ p, EdgeMapProof.Boundary s.graph u v p ∧ Kinds u v p ∧
    a.next = deduction s u v p ∧ Classifies p a.name

theorem sched_dispatch (hu : u.HYPOTHESIS = false) (hv : v.HYPOTHESIS = false)
    (h : AncestrySchedule.action .mue s u v = some a) : Dispatch s u v a := by
  unfold AncestrySchedule.action at h
  cases q : AncestrySchedule.next .mue s u v with
  | none => simp [q] at h
  | some out =>
    obtain ⟨name,z⟩ := out
    simp only [q,Bind.bind,Option.bind] at h
    split at h
    · cases h
      simp only [AncestrySchedule.next] at q
      split at q
      · rename_i p matched
        split at q
        · cases q
          exact .inr ⟨_,EdgeMapProof.ordinary matched,ordinary_kinds hu hv matched,rfl,
            named_plan matched hu hv (.inr (.inl rfl))⟩
        · contradiction
      · cases j : joint s u v with
        | none => simp [j] at q
        | some y =>
          simp only [j,Option.map_some,Option.some.injEq,Prod.mk.injEq] at q
          exact .inl ⟨by change joint s u v = some z;rw [← q.2,j],q.1.symm⟩
    · contradiction

theorem primary_dispatch (hu : u.HYPOTHESIS = false) (hv : v.HYPOTHESIS = false)
    (h : EmptyRoute.action .mue s u v = some a) : Dispatch s u v a := by
  cases g : GuardedContraction.action .mue s u v with
  | some z =>
    simp only [EmptyRoute.action,g] at h
    cases h
    cases hp : Contraction.plan s.graph u v with
    | error m =>
      simp only [GuardedContraction.action,hp] at g
      exact sched_dispatch hu hv g
    | ok p =>
      simp only [GuardedContraction.action,hp] at g
      split at g
      · exact sched_dispatch hu hv g
      · split at g
        · cases g
          exact .inr ⟨_,EdgeMapProof.ordinary hp,ordinary_kinds hu hv hp,rfl,
            named_plan hp hu hv (.inr (.inl rfl))⟩
        · contradiction
  | none =>
    cases hp : EmptyRoute.plan s.graph u v with
    | error m => simp [EmptyRoute.action,g,hp] at h
    | ok p =>
      simp only [EmptyRoute.action,g,hp] at h
      split at h
      · cases h
        refine .inr ⟨_,EdgeMapProof.marked hp,marked_kinds hu hv hp,rfl,?_⟩
        cases hm : Contraction.plan (EmptyRoute.mark s.graph) u v with
        | error m => simp [EmptyRoute.plan,hm,Except.map] at hp
        | ok q =>
          simp only [EmptyRoute.plan,hm,Except.map,Except.ok.injEq] at hp
          subst p
          exact named_plan hm hu hv (.inr (.inr rfl))
      · contradiction

theorem dispatch (src : GeneratedFamily t) (past : Reach t s)
    (mem : (u,v) ∈ pending .mue s.graph) (act : rulesStep .mue s u v = .ok a) :
    Dispatch s u v a := by
  obtain ⟨hu,hv⟩ := no_mue_hypothesis src past mem
  cases ordinary : EmptyRoute.action .mue s u v with
  | some z =>
    have eq : z = a := by simpa [rulesStep,ordinary,Option.orElse,Option.elim] using act
    subst z
    exact primary_dispatch hu hv ordinary
  | none =>
    have sep := (rules_origin act).resolve_left (by simp [ordinary])
    obtain ⟨q,h,eq⟩ := ContractionScan.separate_writer sep
    obtain ⟨_,_,ne,_⟩ := pending_pair _ _ _ _ mem
    refine .inr ⟨_,EdgeMapProof.separate ne h,separate_kinds hu hv h,eq,.inl ?_⟩
    rw [fallback_name act ordinary]
    unfold InClass
    decide +kernel

end DLDS.NonHamiltonicity.RulesAlone
