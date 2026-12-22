import DLDS.NonHamiltonicity.RulesAlone.GeneratedSyntax

/-!
For a pair at a sufficiently low level, the possible side formulas and their peers determine
when the consumers coincide. This excludes a separate use in the aligned case.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open NonHamiltonicity NonHamiltonicity.GraphProof
open Compression Compression.HorizontalCompressionInput Compression.Fusion Compression.SharingFamily
open Flow

def Side (n : Nat) (a : Formula) : Prop := ∃ i v, i ≤ n ∧ a = position i v >> result

def Peer (g : Graph) (x : Vertex) : Prop :=
  ∃ y ∈ g.NODES, x ≠ y ∧ x.LEVEL = y.LEVEL ∧ x.FORMULA = y.FORMULA

def Protected {t : ProofTree} {g : Graph} (n k : Nat) (a : Address (ndTreeToGraph t) g) : Prop :=
  ∀ e ∈ (ndTreeToGraph t).EDGES, k ≤ e.START.LEVEL → e.START.HYPOTHESIS = false →
    Side n e.START.FORMULA → a.need e.START = [] → ¬a.Idle e →
    (a.f e.START).COLLAPSED = false ∧ Peer g (a.f e.START)

def Guarded (t : ProofTree) (n k : Nat) (s : State) : Prop :=
  Reach t s ∧ ∃ a : Address (ndTreeToGraph t) s.graph, Protected n k a

variable {t : ProofTree} {n k : Nat} {s : State} {x y u v : Vertex} {e i : Deduction}
  {f f' : Formula} {g : Graph}

theorem Side.ne (h : Side n f) : f ≠ result := by
  obtain ⟨_,_,_,rfl⟩ := h
  intro bad;cases bad

theorem Feeds.sided (h : Feeds n f f') (eq : f = result) : Side n f' := by
  cases h with
  | intro i v le _ => exact ⟨_,_,le,rfl⟩
  | side | closing => cases eq
  | copied => exact (position_ne_result _ _ eq).elim
  | last | more => exact (choices_ne_result _ _ eq).elim

theorem Feeds.side_part (h : Feeds n f f') (a : Side n f) :
    ∃ i j, j < n ∧ f' = choices i (vertices j) ∧ f = position i (j+1) >> result := by
  cases h with
  | intro => exact (a.ne rfl).elim
  | side i j _ lt => exact ⟨_,_,lt,rfl,rfl⟩
  | closing v =>
    obtain ⟨_,_,le,eq⟩ := a
    have := (position_eq_position ..).mp (Formula.implication.inj eq).1
    omega
  | last | more =>
    obtain ⟨_,_,_,eq⟩ := a
    exact (choices_ne_position_imp _ _ _ _ _ eq).elim
  | copied => obtain ⟨_,_,_,eq⟩ := a; cases eq

theorem FeedTarget (src : GeneratedFamily t) (past : Reach t s) (he : e ∈ s.graph.EDGES) :
    e.END.HYPOTHESIS = false := by
  have mem := (domain_endpoints _ (formed_replay src past) e he).2
  apply Bool.eq_false_iff.mpr
  intro hyp
  have no := (family_separated src past _ mem hyp _ mem rfl rfl).2
  have yes : e ∈ MixedEliminationContraction.incoming s.graph e.END :=
    List.mem_filter.mpr ⟨he,by simp⟩
  rw [no] at yes; contradiction

theorem peer_pending (hx : x ∈ g.NODES) (h : x.HYPOTHESIS = false)
    (hy : y ∈ g.NODES) (ne : x ≠ y) (level : x.LEVEL = y.LEVEL) (same : x.FORMULA = y.FORMULA) :
    (x,y) ∈ pending .mue g ∨ (y,x) ∈ pending .mue g := by
  rcases Adaptive.collision_pair _ _ _ hx hy ne level same with a|a
  · exact .inl (List.mem_mergeSort.mpr (List.mem_filter.mpr ⟨a,by simp [pureHyp,h]⟩))
  · exact .inr (List.mem_mergeSort.mpr (List.mem_filter.mpr ⟨a,by simp [pureHyp,h]⟩))

def Core (n : Nat) (f : Formula) : Prop :=
  f = result ∨ Side n f ∨ ∃ i j, f = choices i (vertices j)

theorem Feeds.core (h : Feeds n f f') : Core n f' := by
  cases h with
  | intro i v le => exact .inr (.inl ⟨_,_,le,rfl⟩)
  | side | more => exact .inr (.inr ⟨_,_,rfl⟩)
  | last | closing | copied => exact .inl rfl

def LowEnough (n : Nat) (g : Graph) (u : Vertex) : Prop :=
  ∀ p ∈ pending .mue g, Core n p.1.FORMULA → u.LEVEL ≤ p.1.LEVEL

theorem LowEnough.unique (low : LowEnough n g u) (important : Core n x.FORMULA) (hx : x ∈ g.NODES) (derived : x.HYPOTHESIS = false)
    (lt : x.LEVEL < u.LEVEL) : ¬Peer g x := by
  rintro ⟨y,hy,ne,level,same⟩
  rcases peer_pending hx derived hy ne level same with a|a
  · exact Nat.not_le.mpr lt (low _ a important)
  · exact Nat.not_le.mpr (level ▸ lt : y.LEVEL < u.LEVEL) (low _ a (by change Core n y.FORMULA; rwa [← same]))

theorem LowEnough.consumer (low : LowEnough n s.graph u) (sc : Scheme t n k) (past : Reach t s)
    (mem : (u,v) ∈ pending .mue s.graph) (ne : u.FORMULA ≠ result)
    (hi : i ∈ s.graph.EDGES) (he : e ∈ s.graph.EDGES)
    (here : i.START = u) (there : e.START = v) : i.END = e.END := by
  have wf := formed_replay sc.1 past
  have lev := domain_levels _ wf
  have a := lev i hi
  have b := lev e he
  rw [here] at a
  rw [there] at b
  obtain ⟨_,_,_,eq,form⟩ := pending_pair _ _ _ _ mem
  obtain ⟨hu,hv⟩ := no_mue_hypothesis sc.1 past mem
  have rules := sc.grammar past
  have bound := sc.level past mem
  have one := rules.uses _ hi (by rw [here];omega) (by rwa [here])
  have two := rules.uses _ he (by rw [there];omega) (by rwa [there])
  rw [here] at one
  rw [there,← form] at two
  by_contra diff
  exact low.unique one.core (domain_endpoints _ wf _ hi).2 (FeedTarget sc.1 past hi) (by omega)
    ⟨_,(domain_endpoints _ wf _ he).2,diff,by omega,one.determined two ne⟩

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.MixedEliminationContraction
open NonHamiltonicity.GraphProof
open Flow

def Aligned (g : Graph) (u v : Vertex) : Prop :=
  ∀ i ∈ outgoing g u, ∀ e ∈ outgoing g v, i.END = e.END

variable {n k : Nat} {s : State} {u v : Vertex} {t : ProofTree} {g : Graph}
  {p : Contraction.Plan} {q : Fan.Plan}

theorem LowEnough.align (low : LowEnough n s.graph u) (sc : Scheme t n k) (past : Reach t s)
    (mem : (u,v) ∈ pending .mue s.graph) (ne : u.FORMULA ≠ result) : Aligned s.graph u v := by
  intro i hi e he
  obtain ⟨a,b⟩ := (Fan.outgoing_member _ _ _).mp hi
  obtain ⟨c,d⟩ := (Fan.outgoing_member _ _ _).mp he
  exact low.consumer sc past mem ne a c b d

theorem aligned_plan (ok : Contraction.plan g u v = .ok p) (align : Aligned g u v) :
    p.edgeCase = true := by
  have m := Flow.Fusion.matched_boundary _ _ _ _ ok
  rw [m.edgeCase,m.outgoingLeft]
  exact List.all_eq_true.mpr (fun i hi => beq_iff_eq.mpr
    (align _ hi _ (by rw [m.outgoingRight];simp)))

theorem aligned_marked (ok : EmptyRoute.plan g u v = .ok p) (align : Aligned g u v) :
    p.edgeCase = true := by
  cases hp : Contraction.plan (EmptyRoute.mark g) u v with
  | error msg => simp [EmptyRoute.plan,hp,Except.map] at ok
  | ok q =>
    simp only [EmptyRoute.plan,hp,Except.map,Except.ok.injEq] at ok
    subst p
    apply aligned_plan hp
    intro i hi e he
    have restored (x i) (m : i ∈ outgoing (EmptyRoute.mark g) x) :
        EmptyRoute.unmark g i ∈ outgoing g x := by
      rw [← EdgeMapProof.restore g x]; exact List.mem_map.mpr ⟨i,m,rfl⟩
    simpa only [EdgeMapProof.restoreEnd] using align _ (restored _ _ hi) _ (restored _ _ he)

theorem separate_unaligned {z : State} (ok : DistinctUses.plan s u v = .ok z) :
    ¬Aligned s.graph u v := by
  have both := shared ok
  unfold DistinctUses.hasSharedAndSeparateConsumers at both
  split at both <;> try contradiction
  rename_i ro eq
  obtain ⟨i,hi,ne⟩ := List.any_eq_true.mp (Bool.and_eq_true_iff.mp both).2
  exact fun align => bne_iff_ne.mp ne (align i hi _ (by rw [eq];simp))

theorem fan_tests (hp : Fan.plan s u v = .ok q) :
    u.COLLAPSED = true ∧ 0 < u.LEVEL ∧
    (∃ kind, Contraction.freshKind s.graph v = some kind) ∧
    Contraction.attachedFresh s.graph v q.freshUse = true ∧
    q.priorUses ≠ [] ∧
    (q.priorUses.all fun e => s.graph.NODES.contains e.END && e.END.LEVEL+1 == u.LEVEL) = true ∧
    ((arriving s.graph v).all fun a => a.COLOURS.head? == some 0) = true := by
  unfold Fan.plan at hp
  repeat' first | contradiction | split at hp | dsimp at hp
  all_goals
    cases hp
    simp_all; omega

theorem aligned_fan (hp : Fan.plan s u v = .ok q) (align : Aligned s.graph u v) :
    ∃ i, outgoing s.graph u = [i] ∧ i.END = q.freshUse.END := by
  have m := Fan.plan_presentation _ _ _ _ hp
  have nd := (Fan.plan_checks _ _ _ _ hp).2.2.1
  have active := (fan_tests hp).2.2.2.2.1
  rw [m.prior] at nd active
  have atV : q.freshUse ∈ outgoing s.graph v := by rw [m.fresh];simp
  cases eq : outgoing s.graph u with
  | nil => contradiction
  | cons i xs =>
    rw [eq] at nd
    have same := align i (by rw [eq];simp) _ atV
    refine ⟨i,?_,same⟩
    cases xs with
    | nil => rfl
    | cons j js =>
      have same' := align j (by rw [eq];simp) _ atV
      simp [same,same'] at nd

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.MixedEliminationContraction
open NonHamiltonicity.GraphProof
open Flow

variable {s : State} {u v : Vertex} {h : String} {p : Fan.Plan} {a : Adaptive.Action s}

theorem prior_quiet (pair : EdgeMapProof.Pair s.graph u v) (hv : v.HYPOTHESIS = false)
    (hp : Fan.plan s u v = .ok p) (align : Aligned s.graph u v)
    (none : Contraction.plan s.graph u v = .error h) : Quiet s.graph v := by
  intro r hr atV
  obtain ⟨f,pos,⟨kind,found⟩,att,_,out,heads⟩ := fan_tests hp
  have m := Fan.plan_presentation _ _ _ _ hp
  obtain ⟨i,left,dest⟩ := aligned_fan hp align
  have guard : (u != v && u.LEVEL == v.LEVEL && 0 < u.LEVEL && u.FORMULA == v.FORMULA) = true := by
    simp only [Bool.and_eq_true,bne_iff_ne,beq_iff_eq,decide_eq_true_eq]
    exact ⟨⟨⟨pair.ne,pair.lev⟩,pos⟩,pair.form⟩
  have active : (arriving s.graph v).isEmpty = false := by
    have hm : r ∈ arriving s.graph v := List.mem_filter.mpr ⟨hr,beq_iff_eq.mpr atV⟩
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

def PlanOrJoint (s : State) (u v : Vertex) (a : Adaptive.Action s) : Prop :=
  ((∃ msg, Contraction.plan s.graph u v = .error msg) ∧ joint s u v = some a.next) ∨
    ∃ p, EdgeMapProof.Boundary s.graph u v p ∧ Kinds u v p ∧ a.next = deduction s u v p ∧
      (Aligned s.graph u v → p.edgeCase = true)

theorem scheduled_source (hu : u.HYPOTHESIS = false) (hv : v.HYPOTHESIS = false)
    (ok : AncestrySchedule.action .mue s u v = some a) : PlanOrJoint s u v a := by
  unfold AncestrySchedule.action at ok
  cases q : AncestrySchedule.next .mue s u v with
  | none => simp [q] at ok
  | some out =>
    obtain ⟨name,z⟩ := out
    simp only [q,Bind.bind,Option.bind] at ok
    split at ok
    · cases ok
      simp only [AncestrySchedule.next] at q
      split at q
      · rename_i p matched
        split at q
        · cases q
          exact .inr ⟨_,EdgeMapProof.ordinary matched,ordinary_kinds hu hv matched,rfl,aligned_plan matched⟩
        · contradiction
      · rename_i msg err
        cases j : joint s u v with
        | none => simp [j] at q
        | some y =>
          simp only [j,Option.map_some,Option.some.injEq,Prod.mk.injEq] at q
          exact .inl ⟨⟨_,err⟩,by change joint s u v = some z;rw [← q.2,j]⟩
    · contradiction

theorem step_source (ne : u ≠ v) (hu : u.HYPOTHESIS = false) (hv : v.HYPOTHESIS = false)
    (act : rulesStep .mue s u v = .ok a) : PlanOrJoint s u v a := by
  rcases rules_origin act with ok|sep
  · cases g : GuardedContraction.action .mue s u v with
    | some z =>
      simp only [EmptyRoute.action,g] at ok
      cases ok
      cases hp : Contraction.plan s.graph u v with
      | error m =>
        simp only [GuardedContraction.action,hp] at g
        exact scheduled_source hu hv g
      | ok p =>
        simp only [GuardedContraction.action,hp] at g
        split at g
        · exact scheduled_source hu hv g
        · split at g
          · cases g
            exact .inr ⟨_,EdgeMapProof.ordinary hp,ordinary_kinds hu hv hp,rfl,aligned_plan hp⟩
          · contradiction
    | none =>
      cases hp : EmptyRoute.plan s.graph u v with
      | error m => simp [EmptyRoute.action,g,hp] at ok
      | ok p =>
        simp only [EmptyRoute.action,g,hp] at ok
        split at ok
        · cases ok
          exact .inr ⟨_,EdgeMapProof.marked hp,marked_kinds hu hv hp,rfl,aligned_marked hp⟩
        · contradiction
  · obtain ⟨p,ok,eq⟩ := ContractionScan.separate_writer sep
    exact .inr ⟨_,EdgeMapProof.separate ne ok,separate_kinds hu hv ok,eq,
      fun align => (separate_unaligned sep align).elim⟩

end DLDS.NonHamiltonicity.RulesAlone
