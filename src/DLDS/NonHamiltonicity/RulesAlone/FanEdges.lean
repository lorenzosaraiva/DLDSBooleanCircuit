import DLDS.NonHamiltonicity.RulesAlone.SiblingInputs

/-!
A collapsed source with just one consumer has an outgoing edge of color zero with an empty
label. The effect of a fan on this edge determines which fresh inputs acquire a record.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput Flow Flow.Semantic
open Compression.MixedEliminationContraction NonHamiltonicity.GraphProof

def SingleConsumerLabels (g : Graph) : Prop :=
  ∀ x ∈ g.NODES, x.COLLAPSED = true → x.HYPOTHESIS = false → ∀ y,
    (∀ e ∈ g.EDGES, e.START = x → e.END = y) →
    ∀ i ∈ g.EDGES, i.START = x → i.COLOUR = 0 ∧ i.DEPENDENCY = []

def FanEdge (g : Graph) (u v : Vertex) (c : Deduction → Deduction) : Prop :=
  Aligned g u v → ∀ e ∈ g.EDGES, (e.START = u ∨ e.START = v) →
    (c e).COLOUR = 0 ∧ (c e).DEPENDENCY = []

variable {g h : Graph} {n k : Nat} {u v x : Vertex} {c : Deduction → Deduction}
  {s : State} {t : ProofTree} {p : Contraction.Plan}

theorem SingleConsumerLabels.solo (old : SingleConsumerLabels g) : UniqueOutgoing g := by
  intro x hx hc hd y all i hi si j hj sj
  obtain ⟨a,b⟩ := old _ hx hc hd y all _ hi si
  obtain ⟨a',b'⟩ := old _ hx hc hd y all _ hj sj
  exact deduction_fields i j (si.trans sj.symm) ((all _ hi si).trans (all _ hj sj).symm)
    (a.trans a'.symm) (b.trans b'.symm)

theorem fixed_dest (wf : WellFormed g) (pair : EdgeMapProof.Pair g u v)
    {i : Deduction} (hi : i ∈ g.EDGES) (le : i.START.LEVEL ≤ u.LEVEL) :
    location u v i.END = i.END := by
  have lv := pair.lev
  have ht := domain_levels _ wf _ hi
  rw [location_point,if_neg]
  rintro (l|l) <;> rw [l] at ht <;> omega

theorem SingleConsumerLabels.move (old : SingleConsumerLabels g) (wf : WellFormed g) (high : FreshAbove g u.LEVEL)
    (numbers : (g.NODES.map Vertex.NUMBER).Nodup) (pair : EdgeMapProof.Pair g u v)
    (m : CollapseMap g h u v (Contraction.replacement u v) (location u v) c)
    (rule : FanEdge g u v c) : SingleConsumerLabels h := by
  intro x hx flag der y only i hi si
  obtain ⟨e,he,rfl⟩ := m.edges _ hi
  rw [m.start] at si
  have lev := pair.lev
  have dest (j : Deduction) (hj : j ∈ g.EDGES) (le : j.START.LEVEL ≤ u.LEVEL)
      (loc : location u v j.START = x) : j.END = y := by
    have eq := only _ (m.member _ hj) (by rwa [m.start])
    rwa [m.finish,fixed_dest wf pair hj le] at eq
  by_cases eq : x = Contraction.replacement u v
  · apply rule _ e he
    · rw [eq,m.point] at si
      split at si
      · assumption
      · left
        exact List.inj_on_of_nodup_map numbers (domain_endpoints _ wf _ he).1 pair.hu
          (show e.START.NUMBER = (Contraction.replacement u v).NUMBER from congrArg Vertex.NUMBER si)
    · intro j hj r hr
      obtain ⟨a,b⟩ := (Fan.outgoing_member _ _ _).mp hj
      obtain ⟨d,f⟩ := (Fan.outgoing_member _ _ _).mp hr
      exact (dest j a (by rw [b]) (by rw [b,m.left,eq])).trans
        (dest r d (by rw [f,lev]) (by rw [f,m.right,eq])).symm
  · have diff : location u v e.START ≠ Contraction.replacement u v := by rwa [si]
    have fixed := m.fixed diff
    have oldX := fixed.symm.trans si
    have mem := (domain_endpoints _ wf _ he).1
    rw [← oldX] at flag der
    have le : e.START.LEVEL ≤ u.LEVEL := by
      by_contra! ht;rw [high.1 _ mem ht] at flag;contradiction
    rw [(m.ordinary _ diff).1,(m.ordinary _ diff).2]
    exact old _ mem flag der y (fun j hj es => dest j hj (by rwa [es]) (by rwa [es])) _ he rfl

theorem plan_fan (aligned : Aligned g u v → p.edgeCase = true) :
    FanEdge g u v (transportDeduction u v p) := by
  intro a e _ src
  rcases src with l|l <;> simp [transportDeduction,transportUse,l,aligned a]

theorem origins_plan (pair : EdgeMapProof.Pair s.graph u v) (bd : EdgeMapProof.Boundary s.graph u v p)
    (before : RecordOrigins s.graph) : RecordOrigins (deduction s u v p).graph := by
  have mapping := plan_map pair bd
  intro b hb
  simp only [deduction,deductionGraph,List.mem_eraseDups,records,List.mem_append] at hb
  rcases hb with (kept|left)|right
  · obtain ⟨a,ha,hb⟩ := List.mem_flatMap.mp kept
    exact carry_origin mapping (before a (List.mem_filter.mp ha).1) b hb
  · exact side_origin mapping before u mapping.left p.leftKind b left
  · exact side_origin mapping before v mapping.right p.rightKind b right

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction NonHamiltonicity.GraphProof
open Flow Flow.AuthorizedColourWalk Flow.Routes Flow.Semantic

variable {g h : Graph} {u v x z : Vertex} {p : Fan.Plan} {t : ProofTree} {s : State}
  {b : Shift g h} {w : ColourPath} {e : Deduction} {es : List Deduction}

theorem walk_along (walk : Walk g x w z) : ∃ ds, Along g x ds z ∧ colours ds = w := by
  induction walk with
  | nil => exact ⟨[],.stop _,rfl⟩
  | @cons d _ _ he _ ih =>
    obtain ⟨ds,path,rfl⟩ := ih
    exact ⟨_,.step he path,rfl⟩

theorem Shift.retains (b : Shift g h) (real : Realized g) (stay : ¬b.moves x)
    (yes : ¬Quiet g x) : ¬Quiet h (b.f x) := by
  unfold Quiet at yes
  push_neg at yes
  obtain ⟨r,hr,rfl⟩ := yes
  obtain ⟨ds,path,eq⟩ := walk_along (real _ hr)
  have hd : Recorded g r.END ds := ⟨_,path,by rw [eq];exact hr⟩
  exact (b.keep _ _ stay hd).present

theorem wake_input (cert : Address (ndTreeToGraph t) g) (b : Shift g h)
    (he : e ∈ g.EDGES) (move : b.moves e.END) : ¬Quiet h (b.f e.START) := by
  obtain ⟨i,hi,_,dest⟩ := cert.cover.back e he
  have positive := b.positive _ move
  rw [dest,cert.cover.level] at positive
  exact (cert.upper_word b (encodeNDTreeAt_edges_attached t 0 1 _ hi).2 positive
    (by rwa [← dest]) he dest).present

def NewCollapse (u v : Vertex) (b : Shift g h) : Prop :=
  ∀ x, x.COLLAPSED = false → (b.f x).COLLAPSED = true → ¬b.moves x →
    x = v ∧ u.COLLAPSED = true ∧ ¬Quiet h (b.f v) ∧
    (u.FORMULA ≠ result → Quiet g u) ∧
    ∃ i ∈ outgoing g u, ∃ r ∈ outgoing g v, i.END = r.END

theorem fan_wakes
    (hp : Fan.plan s u v = .ok p) (e : Deduction) :
    ¬ Quiet (JointRecolour.apply (Fan.applyPlan s u v p)
      (rewriteDeduction u v (Contraction.replacement u v) e)).graph (location u v v) := by
  have info := Fan.plan_presentation s u v p hp
  have hr : p.freshUse ∈ outgoing s.graph v := by rw [info.fresh];simp
  obtain ⟨hm,hs⟩ := (Fan.outgoing_member _ _ _).mp hr
  have map := fan_mapping _ _ _ _ info
  let f := Preservation.fanEdge u v p p.freshUse
  have valid : f ∈ (Fan.applyPlan s u v p).graph.EDGES := map.member _ hm
  have start : f.START = location u v v := (map.start _).trans (congrArg _ hs)
  have recd : Recorded (Fan.applyPlan s u v p).graph f.START [f] := by
    refine ⟨_,.step valid (.stop _),?_⟩
    have entry : Ancestral.path p.freshUse.END v [p.channel] ∈ Fan.records s.graph v p :=
      List.mem_append_right _ List.mem_cons_self
    apply List.mem_eraseDups.mpr
    refine List.mem_map.mpr ⟨_,entry,?_⟩
    rw [start]
    simp [colours,f,Preservation.fanEdge,Contraction.mapAncestor,location]
  rw [← start]
  exact (recd.recolour _).present

theorem left_quiet {msg : String} (pair : EdgeMapProof.Pair s.graph u v) (hv : v.HYPOTHESIS = false)
    (hp : Fan.plan s u v = .ok p) (align : Aligned s.graph u v)
    (none : Contraction.plan s.graph u v = .error msg) : Quiet s.graph u := by
  intro r hr atV
  obtain ⟨f,pos,⟨kind,found⟩,att,_,out,heads⟩ := fan_tests hp
  have m := Fan.plan_presentation _ _ _ _ hp
  obtain ⟨i,left,dest⟩ := aligned_fan hp align
  have guard : (u != v && u.LEVEL == v.LEVEL && 0 < u.LEVEL && u.FORMULA == v.FORMULA) = true := by
    simp only [Bool.and_eq_true,bne_iff_ne,beq_iff_eq,decide_eq_true_eq]
    exact ⟨⟨⟨pair.ne,pair.lev⟩,pos⟩,pair.form⟩
  have active : (arriving s.graph u).isEmpty = false := by
    have hm : r ∈ arriving s.graph u := List.mem_filter.mpr ⟨hr,beq_iff_eq.mpr atV⟩
    simp [List.ne_nil_of_mem hm]
  have other : (kind == Contraction.Kind.hypothesis) = false := by
    rcases derived_kind found hv with eq|eq <;> simp [eq]
  rw [m.prior] at out
  simp only [Contraction.plan,guard,f,found,m.fresh,att,other,left,dest,active,heads,
    beq_self_eq_true,Bind.bind,Except.bind,Pure.pure,Except.pure,
    Bool.not_true,Bool.not_false,Bool.false_eq_true,if_false,if_true,
    Bool.false_and,Bool.true_and,Bool.and_false,Bool.and_true,Bool.or_false,
    Bool.or_true,List.isEmpty_cons,List.all_cons,List.all_nil] at none
  have ep : p.freshUse.END ∈ s.graph.NODES ∧ p.freshUse.END.LEVEL+1 = u.LEVEL := by simpa [left,dest] using out
  simp [ep.1,ep.2] at none

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction NonHamiltonicity.GraphProof
open Flow Flow.Semantic Flow.Routes

structure Effect {g h : Graph} (u v : Vertex) (b : Shift g h) : Prop where
  level : AtLevel u v b
  special : NewCollapse u v b
  edges : h.EDGES.Nodup
  paths : NonemptyPaths h
  origins : RecordOrigins h
  mapping : ∃ c, CollapseMap g h u v (Contraction.replacement u v) (location u v) c ∧ FanEdge g u v c

variable {s z : State} {u v : Vertex} {p : Fan.Plan} {e : Deduction} {es : List Deduction}
  {t : ProofTree} {n k : Nat} {a : Adaptive.Action s}

theorem fan_detail (pair : EdgeMapProof.Pair s.graph u v) (hu : u.HYPOTHESIS = false)
    (hv : v.HYPOTHESIS = false) (levels : UnitLevels s.graph) (old : SingleConsumerLabels s.graph)
    (hp : Fan.plan s u v = .ok p) (hc : p.common = e :: es)
    (normal : ∃ msg, Contraction.plan s.graph u v = .error msg)
    (common : u.FORMULA ≠ result → Aligned s.graph u v) :
    NewCollapse u v (fan_shift pair levels hp hc) ∧
    CollapseMap s.graph (JointRecolour.apply (Fan.applyPlan s u v p)
      (rewriteDeduction u v (Contraction.replacement u v) e)).graph u v
      (Contraction.replacement u v) (location u v) (jointEdge u v p e) ∧
    FanEdge s.graph u v (jointEdge u v p e) := by
  have info := Fan.plan_presentation _ _ _ _ hp
  have he : e ∈ p.common := by rw [hc];simp
  rw [info.groups,info.prior] at he
  obtain ⟨prior,hit⟩ := List.mem_filter.mp he
  have right : p.freshUse ∈ outgoing s.graph v := by rw [info.fresh];simp
  have f := (fan_tests hp).1
  refine ⟨?_,?_,?_⟩
  · intro x fresh flag _
    have eq : x = v := by
      by_contra nv
      have nu : x ≠ u := by intro eq;rw [eq,f] at fresh;contradiction
      change (location u v x).COLLAPSED = true at flag
      simp [location_point,nv,nu,fresh] at flag
    exact ⟨eq,f,fan_wakes hp e,fun ne => left_quiet pair hv hp (common ne) normal.choose_spec,
      _,prior,_,right,beq_iff_eq.mp hit⟩
  · have source := ((Fan.outgoing_member _ _ _).mp prior).2
    exact (fan_collapse s u v p pair.ne pair.form hp).recolour
      (rewriteDeduction u v (Contraction.replacement u v) e)
      (by simp [rewriteDeduction,replaceEndpoint,source])
  · intro align i hi src
    rcases src with l|r
    · obtain ⟨zero,nil⟩ := old _ pair.hu f hu p.freshUse.END (fun j hj sj =>
        align j ((Fan.outgoing_member _ _ _).mpr ⟨hj,sj⟩) _ right) _ hi l
      exact (joint_use info hc i).elim id (fun h => ⟨h.1.trans zero,h.2.trans nil⟩)
    · have mem := (Fan.outgoing_member s.graph v i).mpr ⟨hi,r⟩
      rw [info.fresh] at mem
      simp [List.mem_singleton.mp mem,jointEdge,EdgeMapProof.freshSelected info hc,JointRecolour.edgeMap]

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction NonHamiltonicity.GraphProof
open Flow Flow.Semantic Flow.Routes

variable {s z : State} {u v : Vertex} {t : ProofTree} {n k : Nat} {a : Adaptive.Action s}

theorem joint_effect (old : SingleConsumerLabels s.graph) (hu : u.HYPOTHESIS = false)
    (orig : RecordOrigins s.graph) (paths : NonemptyPaths s.graph) (pair : EdgeMapProof.Pair s.graph u v) (hv : v.HYPOTHESIS = false)
    (levels : UnitLevels s.graph) (matched : joint s u v = some z)
    (normal : ∃ msg, Contraction.plan s.graph u v = .error msg)
    (common : u.FORMULA ≠ result → Aligned s.graph u v) :
    ∃ b : Shift s.graph z.graph, Effect u v b := by
  have ori := joint_origins _ _ _ _ pair.ne pair.form orig matched
  have path := joint_nonempty_paths _ _ _ _ paths matched
  obtain ⟨msg,err⟩ := normal
  simp only [joint,Bind.bind,Option.bind] at matched
  cases hp : Fan.plan s u v with
  | error why => simp [hp,Except.toOption] at matched
  | ok p =>
    cases hc : p.common with
    | nil => simp [hp,Except.toOption,hc] at matched
    | cons e es =>
      have atLevel : AtLevel u v (fan_shift pair levels hp hc) := by
        refine ⟨rfl,fun _ m => m.elim,?_,?_⟩
        · intro i hi hz nonzero
          exact (nonzero ((joint_use (Fan.plan_presentation _ _ _ _ hp) hc i).elim
            And.left (fun h => h.1.trans hz))).elim
        · intro x fresh _ ne ready
          have nu : x ≠ u := by
            intro eq;rw [eq,(fan_tests hp).1] at fresh;contradiction
          have nv : x ≠ v := by
            intro eq;subst x
            exact ready (prior_quiet pair hv hp (common (by rwa [pair.form])) err)
          change (location u v x).COLLAPSED = false
          simpa [location_point,nv,nu] using fresh
      obtain ⟨exc,cm,fe⟩ := fan_detail pair hu hv levels old hp hc ⟨msg,err⟩ common
      simp only [hp,Except.toOption,hc] at matched
      repeat' first | contradiction | split at matched | dsimp at matched
      all_goals cases matched; exact ⟨_,atLevel,exc,List.eraseDups_nodup' _,path,ori,_,cm,fe⟩

theorem step_effect (old : SingleConsumerLabels s.graph) (orig : RecordOrigins s.graph)
    (paths : NonemptyPaths s.graph) (sc : Scheme t n k) (past : Reach t s)
    (cert : Address (ndTreeToGraph t) s.graph)
    (hp : (u,v) ∈ pending .mue s.graph) (ha : rulesStep .mue s u v = .ok a)
    (high : FreshAbove s.graph u.LEVEL) (low : LowEnough n s.graph u) :
    ∃ b : Shift s.graph a.next.graph, Effect u v b := by
  obtain ⟨hu,hv⟩ := no_mue_hypothesis sc.1 past hp
  obtain ⟨here,_,ne,lev,form⟩ := pending_pair _ _ _ _ hp
  have pair : EdgeMapProof.Pair s.graph u v := ⟨here,ne,lev,form⟩
  have wf := formed_replay sc.1 past
  have levels := domain_levels _ wf
  rcases step_source ne hu hv ha with ⟨err,matched⟩|⟨p,bd,kinds,eq,align⟩
  · exact joint_effect old hu orig paths pair hv levels matched err (low.align sc past hp)
  · rw [eq]
    refine ⟨_,plan_level cert pair bd kinds hu hv levels (high.clean wf lev) (align ∘ low.align sc past hp),
      ?_,List.eraseDups_nodup' _,deduction_nonempty_paths _ _ _ _ paths,
      origins_plan pair bd orig,_,plan_map pair bd,plan_fan align⟩
    intro x fresh flag stay
    have nv : x ≠ v := fun eq => stay (.inl eq)
    have nu : x ≠ u := by
      intro eq;subst x
      have info := kinds.left
      simp only [fresh,Bool.false_eq_true,if_false] at info
      exact stay (.inr ⟨rfl,info.1⟩)
    change (location u v x).COLLAPSED = true at flag
    simp [location_point,nv,nu,fresh] at flag

end DLDS.NonHamiltonicity.RulesAlone
