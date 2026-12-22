import DLDS.NonHamiltonicity.RulesAlone.OpenEdges

/-!
The local conditions at the two selected vertices yield a contraction plan. Comparing
consumers distinguishes a shared parent from the case of both shared and separate uses.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction Flow Flow.Semantic Flow.Routes

variable {g : Graph} {s : State} {u v : Vertex} {i r : Deduction} {p : Contraction.Plan}

def Matches (u v : Vertex) : Prop :=
  (u != v && u.LEVEL == v.LEVEL && 0 < u.LEVEL && u.FORMULA == v.FORMULA) = true

theorem action_of_plan (hv : v ∈ s.graph.NODES) (matchP : Contraction.plan s.graph u v = .ok p) :
    ∃ a, rulesStep .mue s u v = .ok a := by
  have small : (deduction s u v p).graph.NODES.length < s.graph.NODES.length := by
    rw [deduction_nodes]; exact Adaptive.deduction_decreases _ _ _ _ hv
  have on : ∃ a, GuardedContraction.action .mue s u v = some a := by
    by_cases h : SharingActions.supported p = true
    · rw [GuardedContraction.action_supported s u v p matchP h]
      obtain ⟨a,ha,_⟩ := AncestrySchedule.action_exists_of_next .mue s u v hv
        (p.ruleName ++ "+ancestry-paths") (deduction s u v p)
        (by simp [AncestrySchedule.next,matchP,h])
      exact ⟨_,ha⟩
    · simp [GuardedContraction.action,matchP,h,small]
  obtain ⟨a,ha⟩ := on
  exact ⟨a,by simp [rulesStep,EmptyRoute.action_existing _ _ _ _ _ ha,Option.orElse,Option.elim]⟩

theorem plan_for_collapsed_source (guard : Matches u v) (prior : u.COLLAPSED = true)
    (right : Outlet g v r) (ends : Ends g u) (ne : outgoing g u ≠ [])
    (way : (∀ e ∈ outgoing g u, e.END ≠ r.END) ∨
      (∃ i, outgoing g u = [i] ∧ i.END = r.END ∧ arriving g v ≠ [])) :
    ∃ p, Contraction.plan g u v = .ok p := by
  obtain ⟨⟨k,rk,rn⟩,ro,ra,rh⟩ := right
  unfold Matches at guard
  unfold Ends at ends
  unfold Heads at rh
  have no : (outgoing g u).isEmpty = false := by simp [ne]
  rcases way with away|⟨i,lo,same,active⟩
  · have apart : ((outgoing g u).all fun e => e.END != r.END) = true :=
      List.all_eq_true.mpr (fun _ h => bne_iff_ne.mpr (away _ h))
    have diff : ((outgoing g u).all fun e => e.END == r.END) = false := by
      obtain ⟨i,hi⟩ := List.exists_mem_of_ne_nil _ ne
      exact Bool.eq_false_iff.mpr (fun h => away _ hi (beq_iff_eq.mp (List.all_eq_true.mp h _ hi)))
    simp only [Contraction.plan,guard,rk,prior,ro,ra,rn,rh,ends,no,apart,diff,
      Bind.bind,Except.bind,Pure.pure,Except.pure,Bool.not_true,Bool.not_false,
      Bool.false_eq_true,if_false,if_true,Bool.false_and,Bool.true_and,Bool.and_false,
      Bool.and_true,Bool.or_false]
    simp
  · have context : (!(arriving g u).isEmpty || !(arriving g v).isEmpty) = true := by simp [active]
    simp only [Contraction.plan,guard,rk,prior,ro,ra,rn,rh,context,lo,same,
      beq_self_eq_true,Bind.bind,Except.bind,Pure.pure,Except.pure,Bool.not_true,
      Bool.false_eq_true,if_false,if_true,Bool.false_and,Bool.true_and,Bool.and_false,
      Bool.and_true,Bool.or_false,Bool.or_true,List.isEmpty_cons,List.all_cons,List.all_nil]
    simp [lo,same] at ends
    simp [ends]

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction Flow Flow.Semantic Flow.Routes

variable {g : Graph} {s : State} {u v y : Vertex} {r : Deduction}

def nextConsumer (g : Graph) (r : Deduction) : Vertex :=
  {r.END with NUMBER := (g.NODES.map Vertex.NUMBER).foldl max 0 + 1}

def changeEnd (r : Deduction) (y : Vertex) (e : Deduction) :=
  if e == r then { e with END := y } else e

def redirectedGraph (g : Graph) (r : Deduction) (y : Vertex) :=
  dlds (g.NODES ++ [y]) (g.EDGES.map (changeEnd r y)) g.PATHS

theorem beyond (hy : y ∈ g.NODES) (r : Deduction) : y ≠ nextConsumer g r := by
  have high (xs : List Nat) (a : Nat) : a ≤ xs.foldl max a ∧ ∀ j ∈ xs, j ≤ xs.foldl max a := by
    induction xs generalizing a with
    | nil => simp
    | cons b bs ih =>
      rw [List.foldl_cons]
      have prev := ih (max a b)
      exact ⟨(Nat.le_max_left _ _).trans prev.1,fun j hj => by
        rcases List.mem_cons.mp hj with rfl|mem
        · exact (Nat.le_max_right _ _).trans prev.1
        · exact prev.2 _ mem⟩
  intro eq
  have h := (high (g.NODES.map Vertex.NUMBER) 0).2 _ (List.mem_map.mpr ⟨_,hy,rfl⟩)
  have same : y.NUMBER = (g.NODES.map Vertex.NUMBER).foldl max 0 + 1 :=
    congrArg Vertex.NUMBER eq
  omega

theorem view_in (neq : r.END ≠ v) (n : y ≠ v) :
    incoming (redirectedGraph g r y) v = incoming g v := by
  have aux (es : List Deduction) :
      ((es.map (changeEnd r y)).filter fun e => e.END == v) = es.filter (fun e => e.END == v) := by
    induction es with
    | nil => rfl
    | cons i is ih =>
      simp only [List.map_cons,List.filter_cons,ih]
      by_cases eq : i = r
      · subst i;simp [changeEnd,n,neq]
      · simp [changeEnd,eq]
  exact aux _

theorem view_out (g : Graph) (v : Vertex) (r : Deduction) (y : Vertex) :
    outgoing (redirectedGraph g r y) v = (outgoing g v).map (changeEnd r y) := by
  have fixed : (fun e => (changeEnd r y e).START == v) = (fun e : Deduction => e.START == v) := by
    funext e;unfold changeEnd;split <;> rfl
  simp only [outgoing,redirectedGraph,List.filter_map,Function.comp_def,fixed]

theorem Outlet.redirectedGraph (o : Outlet g v r) (lev : r.END.LEVEL+1 = v.LEVEL) (same : y.LEVEL = r.END.LEVEL) :
    Outlet (RulesAlone.redirectedGraph g r y) v {r with END := y} := by
  obtain ⟨⟨j,hj,nj⟩,out,att,heads⟩ := o
  have nr : r.END ≠ v := by intro eq;rw [eq] at lev;omega
  have ny : y ≠ v := by intro eq;rw [eq] at same;omega
  have inputs : incoming (RulesAlone.redirectedGraph g r y) v = incoming g v := view_in nr ny
  refine ⟨⟨j,?_,nj⟩,?_,?_,heads⟩
  · simpa only [Contraction.freshKind,inputs] using hj
  · rw [view_out,out];simp [changeEnd]
  · unfold Contraction.attachedFresh at att ⊢
    rw [inputs]
    simp only [Bool.and_eq_true,List.all_eq_true,List.contains_iff_mem,beq_iff_eq,bne_iff_ne] at att ⊢
    obtain ⟨⟨⟨⟨ord,_⟩,ht⟩,valid⟩,nd⟩ := att
    refine ⟨⟨⟨⟨ord,List.mem_append_right _ (List.mem_singleton_self _)⟩,by omega⟩,?_⟩,nd⟩
    intro i hi
    obtain ⟨⟨mem,pos⟩,diff⟩ := valid i hi
    exact ⟨⟨List.mem_append_left _ mem,pos⟩,diff⟩

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction Flow Flow.Semantic Flow.Routes
open Compression.LocalSelection
open private decreasingUse from DLDS.Compression.ContractionScan.Driver

variable {g : Graph} {s : State} {u v : Vertex} {r : Deduction}

theorem mixed_match (guard : Matches u v) (old : u.COLLAPSED = true)
    (wf : WellFormed g) (right : Outlet g v r) (ne : outgoing g u ≠ []) :
    ∃ p, DistinctUses.distinctPlan g u v = .ok p := by
  let y := nextConsumer g r
  let d := redirectedGraph g r y
  obtain ⟨mem,start⟩ := (Fan.outgoing_member _ v r).mp (by rw [right.out];simp)
  have level := domain_levels _ wf _ mem
  rw [start] at level
  have ro : Outlet d v {r with END := y} := right.redirectedGraph level.symm rfl
  have diff : u ≠ v := bne_iff_ne.mp (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp
    (Bool.and_eq_true_iff.mp guard).1).1).1
  have lo : outgoing d u = outgoing g u :=
    EdgeMapProof.untouched _ _ _ (by rw [start];exact diff.symm) y
  have valid : Ends d u := by
    unfold Ends
    rw [lo]
    apply List.all_eq_true.mpr
    intro e he
    obtain ⟨here,ht⟩ := Bool.and_eq_true_iff.mp (List.all_eq_true.mp (ends_of_domain wf u) e he)
    exact Bool.and_eq_true_iff.mpr ⟨List.contains_iff_mem.mpr
      (List.mem_append_left _ (List.contains_iff_mem.mp here)),ht⟩
  have away (e : Deduction) (he : e ∈ outgoing d u) : e.END ≠ y := by
    rw [lo] at he
    exact beyond (domain_endpoints _ wf _ ((Fan.outgoing_member _ _ _).mp he).1).2 r
  obtain ⟨p,hp⟩ := plan_for_collapsed_source guard old ro valid (by rwa [lo]) (.inl away)
  have mode : p.edgeCase ≠ true := by
    intro pos
    obtain ⟨e,he⟩ := List.exists_mem_of_ne_nil _ ne
    rw [← lo] at he
    have bd := EdgeMapProof.ordinary hp
    have eq := bd.common pos e (by rwa [bd.left])
    have same : p.rightOutgoing = {r with END := y} := List.singleton_inj.mp (bd.right.symm.trans ro.out)
    exact away _ he (eq.trans (congrArg Deduction.END same))
  have found : DistinctUses.distinctPlanUsing Contraction.plan g u v =
      .ok {p with rightOutgoing := r} := by
    unfold DistinctUses.distinctPlanUsing
    rw [right.out]
    change (do
      let p ← Contraction.plan d u v
      if p.edgeCase then throw "distinct-use matching returned a common-use template"
      return {p with rightOutgoing := r}) = _
    simp [hp,mode,Bind.bind,Except.bind,Pure.pure,Except.pure]
  simp [DistinctUses.distinctPlan,found]

theorem mixed_ok (guard : Matches u v) (old : u.COLLAPSED = true)
    (wf : WellFormed s.graph) (hv : v ∈ s.graph.NODES) (right : Outlet s.graph v r)
    (ne : outgoing s.graph u ≠ []) (mix : DistinctUses.hasSharedAndSeparateConsumers s.graph u v = true) :
    ∃ a, rulesStep .mue s u v = .ok a := by
  obtain ⟨p,hp⟩ := mixed_match guard old wf right ne
  have planResult : DistinctUses.plan s u v = .ok (deduction s u v p) := by
    simp [DistinctUses.plan,mix,hp,Bind.bind,Except.bind,Pure.pure,Except.pure]
  have small : (deduction s u v p).graph.NODES.length < s.graph.NODES.length := by
    rw [deduction_nodes];exact Adaptive.deduction_decreases _ _ _ _ hv
  cases act : EmptyRoute.action .mue s u v with
  | some a => exact ⟨a,by simp [rulesStep,act,Option.orElse,Option.elim]⟩
  | none => simp [rulesStep,act,Option.orElse,Option.elim,planResult,decreasingUse,Except.toOption,small]

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction Flow Flow.Semantic Flow.Routes

def UniqueOutgoing (g : Graph) : Prop :=
  ∀ x ∈ g.NODES, x.COLLAPSED = true → x.HYPOTHESIS = false → ∀ y,
    (∀ e ∈ g.EDGES, e.START = x → e.END = y) →
    ∀ i ∈ g.EDGES, i.START = x → ∀ j ∈ g.EDGES, j.START = x → i = j

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction Flow Flow.Semantic Flow.Routes

variable {t : ProofTree} {g : Graph} {n k : Nat} {s : State} {u v : Vertex} {r i : Deduction}
  {a : Adaptive.Action s} {rest : List (Vertex × Vertex)}

theorem shared_parent (ports : BasePorts s.graph k) (src : GeneratedFamily t) (past : Reach t s)
    (pair : EdgeMapProof.Pair s.graph u v) (hi : i ∈ outgoing s.graph u)
    (hr : r ∈ outgoing s.graph v) (same : i.END = r.END) : r.END.COLLAPSED = true := by
  obtain ⟨mi,si⟩ := (Fan.outgoing_member _ _ _).mp hi
  obtain ⟨mr,sr⟩ := (Fan.outgoing_member _ _ _).mp hr
  cases flag : r.END.COLLAPSED with
  | true => rfl
  | false =>
    have eq := ports.inputs (domain_endpoints _ (formed_replay src past) _ mr).2 flag
      (FeedTarget src past mr) mi mr same rfl (by rw [si,sr,pair.form])
    exact (pair.ne (si.symm.trans ((congrArg Deduction.START eq).trans sr))).elim

def SharedAndSeparate (s : State) (u v : Vertex) : Prop :=
  DistinctUses.hasSharedAndSeparateConsumers s.graph u v = true

end DLDS.NonHamiltonicity.RulesAlone
