import DLDS.NonHamiltonicity.RulesAlone.JointActions

/-!
The order of pending pairs keeps vertices fresh above the current level. The queue accounts
for skipped pairs and gives the same level bound after a successful contraction.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Flow
open scoped List

variable {s z : State} {t : ProofTree} {u v : Vertex} {g h : Graph} {a : Adaptive.Action s}
  {k : Nat}

def FreshAbove (g : Graph) (k : Nat) : Prop :=
  (∀ x ∈ g.NODES, k < x.LEVEL → x.COLLAPSED = false) ∧
  (∀ i ∈ g.EDGES, k < i.START.LEVEL → i.COLOUR = 0)

theorem initial_above (t : ProofTree) (k : Nat) : FreshAbove (Compression.initial t).graph k :=
  ⟨fun _ hx _ => ndTreeToGraph_nodes_uncollapsed _ _ hx,
   fun _ hi _ => ndTreeToGraph_edges_colour_zero _ _ hi⟩

theorem FreshAbove.clean (old : FreshAbove g u.LEVEL) (formed : WellFormed g) (eq : u.LEVEL = v.LEVEL) :
    CleanInputs g u v := by
  intro i hi cand
  have lev := domain_levels _ formed
  have h := lev i hi
  rw [cand.level eq] at h
  refine ⟨old.1 _ (domain_endpoints _ formed _ hi).1 (by omega),?_⟩
  intro e he same
  have ht := lev e he
  rw [same] at ht
  exact old.2 e he (by omega)

structure MoveMap (g h : Graph) (u v : Vertex) : Prop where
  nodes : h.NODES = (g.NODES.filter fun a => a != v).map (location u v)
  step : ∃ c, CollapseMap g h u v (Contraction.replacement u v) (location u v) c

theorem dispatch_map (pair : EdgeMapProof.Pair s.graph u v) (d : Dispatch s u v a) :
    MoveMap s.graph a.next.graph u v := by
  have listEq : ((s.graph.NODES.filter fun x => x != v).map fun x =>
      if x == u then Contraction.replacement u v else x) =
      (s.graph.NODES.filter fun x => x != v).map (location u v) := by
    apply List.map_congr_left
    intro x hx
    have diff : x ≠ v := by simpa using (List.mem_filter.mp hx).2
    simp [location_point,diff]
  rcases d with ⟨joint,_⟩|⟨p,b,_,eq,_⟩
  · exact ⟨(joint_nodes joint).trans listEq,joint_collapse s u v _ pair.ne pair.form joint⟩
  · rw [eq]
    exact ⟨listEq,_,plan_map pair b⟩

theorem MoveMap.above (move : MoveMap g h u v) (old : FreshAbove g u.LEVEL) (le : u.LEVEL ≤ k) :
    FreshAbove h k := by
  obtain ⟨c,m⟩ := move.step
  have fixed (x : Vertex) (high : k < (location u v x).LEVEL) :
      location u v x ≠ Contraction.replacement u v := by
    intro eq
    rw [eq] at high
    exact Nat.not_lt.mpr le high
  constructor
  · intro x hx high
    obtain ⟨y,hy,rfl⟩ := m.nodes _ hx
    have stay := m.fixed (fixed _ high)
    rw [stay] at high ⊢
    exact old.1 _ hy (by omega)
  · intro i hi high
    obtain ⟨e,he,rfl⟩ := m.edges _ hi
    rw [m.start] at high
    have ne := fixed _ high
    rw [(m.ordinary _ ne).1]
    rw [m.fixed ne] at high
    exact old.2 e he (by omega)

theorem MoveMap.lower (move : MoveMap g h u v) (pair : EdgeMapProof.Pair g u v)
    {x y : Vertex} (later : (x,y) ∈ pending .mue h) (lt : x.LEVEL < u.LEVEL) :
    (x,y) ∈ pending .mue g := by
  obtain ⟨c,m⟩ := move.step
  have raw := (List.mem_filter.mp (List.mem_mergeSort.mp later)).1
  rw [move.nodes] at raw
  obtain ⟨j,k,hjk,rfl,rfl⟩ := pairs_map_preimage _ (location u v)
    (Fan.location_level _ _ pair.lev) m.formula _ _ raw
  have sub : (g.NODES.filter fun a => a != v) <+ g.NODES := List.filter_sublist
  have old := (pairs_sublist sub).subset hjk
  have same := (pending_pair _ _ _ _ later).2.2.2.1
  have nj : location u v j ≠ Contraction.replacement u v := by
    intro eq; rw [eq] at lt; exact Nat.lt_irrefl _ lt
  have nk : location u v k ≠ Contraction.replacement u v := by
    intro eq; rw [same,eq] at lt; exact Nat.lt_irrefl _ lt
  have eligible : ¬(pureHyp g j = true ∧ pureHyp g k = true) :=
    fun both => mue_pair_eligible _ _ _ later ⟨m.pure_forward both.1 nj,m.pure_forward both.2 nk⟩
  rw [m.fixed nj,m.fixed nk]
  apply List.mem_mergeSort.mpr
  exact List.mem_filter.mpr ⟨old,by cases a : pureHyp g j <;> cases b : pureHyp g k <;> simp_all⟩

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Flow

variable {s : State} {t : ProofTree} {u v : Vertex} {g : Graph} {a : Adaptive.Action s}
  {skip : List Skip} {todo : List (Vertex × Vertex)}

def Ascending (todo : List (Vertex × Vertex)) : Prop :=
  todo.Pairwise (fun a b => a.1.LEVEL ≤ b.1.LEVEL)

structure Queue (g : Graph) (skip : List Skip) (todo : List (Vertex × Vertex)) : Prop where
  sub : todo ⊆ pending .mue g
  all : ∀ p ∈ pending .mue g, skippedB skip (key p) ≠ true → p ∈ todo
  ord : Ascending todo

def Ahead (g : Graph) (skip : List Skip) : Prop :=
  ∀ p ∈ pending .mue g, skippedB skip (key p) ≠ true → FreshAbove g p.1.LEVEL

theorem queue_all (g : Graph) (skip : List Skip) : Queue g skip (pending .mue g) := by
  refine ⟨fun _ h => h,fun _ h _ => h,?_⟩
  have sorted := List.pairwise_mergeSort
    (le := fun a b : Vertex × Vertex => decide (a.1.LEVEL ≤ b.1.LEVEL))
    (by intro a b c ab bc; simp only [decide_eq_true_eq] at *;omega)
    (by intro a b; simp only [Bool.or_eq_true,decide_eq_true_eq];omega)
    ((Adaptive.pairs g.NODES).filter fun p => Phase.mue == Phase.mde || !(pureHyp g p.1 && pureHyp g p.2))
  simpa only [Ascending,pending,decide_eq_true_eq] using sorted

theorem Queue.shrink (q : Queue g skip ((u,v)::todo)) {next : List Skip}
    (more : ∀ k, skippedB skip k = true → skippedB next k = true)
    (seen : skippedB next (key (u,v)) = true) : Queue g next todo := by
  refine ⟨fun _ h => q.sub (List.mem_cons_of_mem _ h),?_,(List.pairwise_cons.mp q.ord).2⟩
  intro p hp fresh
  rcases List.mem_cons.mp (q.all p hp (fun h => fresh (more _ h))) with rfl|h
  · contradiction
  · exact h

theorem more_skip (skip : List Skip) (e : Skip) (k : Nat × Nat) :
    skippedB skip k = true → skippedB (e::skip) k = true := by
  simp only [skippedB,List.contains_iff_mem,List.map_cons]
  exact List.mem_cons_of_mem _

theorem Ahead.next (q : Queue s.graph skip ((u,v)::todo)) (before : Ahead s.graph skip)
    (fresh : skippedB skip (key (u,v)) ≠ true) (step : MoveMap s.graph a.next.graph u v) :
    Ahead a.next.graph skip := by
  have mem := q.sub (List.mem_cons_self (a:=(u,v)))
  obtain ⟨hu,_,ne,level,form⟩ := pending_pair _ _ _ _ mem
  have pair : EdgeMapProof.Pair s.graph u v := ⟨hu,ne,level,form⟩
  rintro ⟨x,y⟩ hp new
  apply step.above (before _ mem fresh)
  by_contra! lt
  have prev := step.lower pair hp lt
  rcases List.mem_cons.mp (q.all _ prev new) with eq|rest
  · cases eq; exact Nat.lt_irrefl _ lt
  · exact (Nat.not_lt.mpr ((List.pairwise_cons.mp q.ord).1 _ rest)) lt

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Flow

variable {s : State} {t : ProofTree} {u v : Vertex} {a : Adaptive.Action s}

theorem formed_replay (src : GeneratedFamily t) (past : Reach t s) : WellFormed s.graph := by
  obtain ⟨wf,cl,ctx,b,eq,_⟩ := generated_tree_properties src
  exact (frame_of_reach eq wf cl past).formed wf cl

end DLDS.NonHamiltonicity.RulesAlone
