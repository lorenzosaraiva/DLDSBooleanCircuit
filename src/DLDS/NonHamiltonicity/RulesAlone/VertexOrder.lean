import DLDS.NonHamiltonicity.RulesAlone.PlanExistence

/-!
The pending list determines the first pair with the same core formula. Vertex numbers preserve
the relative order of their images as the scan proceeds.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open NonHamiltonicity.GraphProof
open scoped List

def FirstTwo (g : Graph) (u v : Vertex) : Prop :=
  (∀ w, (w,u) ∉ Adaptive.pairs g.NODES) ∧ (∀ w, (w,v) ∈ Adaptive.pairs g.NODES → w = u)

def Remaining (n : Nat) (g : Graph) (todo : List (Vertex × Vertex)) : Prop :=
  ∃ pre, pending .mue g = pre ++ todo ∧ ∀ p ∈ pre, ¬Core n p.1.FORMULA

def Ignored (n : Nat) (g : Graph) (skip : List Skip) : Prop :=
  ∀ x ∈ g.NODES, Core n x.FORMULA → ∀ y, skippedB skip (x.NUMBER,y) ≠ true

variable {n k : Nat} {g h : Graph} {u v : Vertex} {rest : List (Vertex × Vertex)}
  {skip : List Skip}

theorem Remaining.low (tail : Remaining n g ((u,v)::rest)) : LowEnough n g u := by
  obtain ⟨pre,eq,bad⟩ := tail
  have ord := (queue_all g []).ord
  rw [eq] at ord
  have last : Ascending ((u,v)::rest) := List.Pairwise.sublist (List.sublist_append_right _ _) ord
  intro p hp key
  rw [eq,List.mem_append] at hp
  rcases hp with h|a
  · exact (bad _ h key).elim
  rcases List.mem_cons.mp a with rfl|m
  · exact Nat.le_refl _
  exact (List.pairwise_cons.mp last).1 _ m

theorem Remaining.shrink (tail : Remaining n g ((u,v)::rest)) (small : ¬Core n u.FORMULA) :
    Remaining n g rest := by
  obtain ⟨pre,eq,bad⟩ := tail
  refine ⟨pre ++ [(u,v)],by rw [eq,List.append_assoc];rfl,?_⟩
  intro p hp
  rcases List.mem_append.mp hp with h|h
  · exact bad p h
  · rw [List.mem_singleton.mp h];exact small

theorem Remaining.first (tail : Remaining n g ((u,v)::rest)) (nd : g.NODES.Nodup)
    (der : u.HYPOTHESIS = false) (important : Core n u.FORMULA) : FirstTwo g u v := by
  classical
  obtain ⟨pre,eq,bad⟩ := tail
  have mem : (u,v) ∈ pending .mue g := by rw [eq];simp
  have hp := List.mem_filter.mp (List.mem_mergeSort.mp mem)
  have raw := hp.1
  have pair := Adaptive.pair_sound _ _ _ raw
  have before (w x : Vertex) (ne : (w,x) ≠ (u,v)) (lev : w.LEVEL = u.LEVEL)
      (same : w.FORMULA = u.FORMULA) (keep : (pureHyp g w && pureHyp g x) ≠ true)
      (sub : [(w,x),(u,v)] <+ Adaptive.pairs g.NODES) : False := by
    let pred := fun p : Vertex × Vertex => Phase.mue == Phase.mde || !(pureHyp g p.1 && pureHyp g p.2)
    have q : pred (w,x) = true := by cases a : pureHyp g w <;> cases b : pureHyp g x <;> simp_all [pred]
    have p : pred (u,v) = true := hp.2
    have filtered : [(w,x),(u,v)] <+ (Adaptive.pairs g.NODES).filter pred := by
      simpa only [List.filter_cons,q,p,if_true,List.filter_nil] using sub.filter pred
    have sorted : [(w,x),(u,v)] <+ pending .mue g :=
      List.pair_sublist_mergeSort (le:=fun a b : Vertex × Vertex => decide (a.1.LEVEL ≤ b.1.LEVEL))
       (fun a b c h₁ h₂ => by simpa using Nat.le_trans (of_decide_eq_true h₁) (of_decide_eq_true h₂))
       (fun a b => by simp only [Bool.or_eq_true,decide_eq_true_eq];omega)
       (by simp [lev]) filtered
    let check := fun p : Vertex × Vertex => decide (Core n p.1.FORMULA)
    have clear : pre.filter check = [] := List.filter_eq_nil_iff.mpr (by
      intro z hz; simp [check,bad z hz])
    have q' : check (w,x) = true := by simp [check,same,important]
    have p' : check (u,v) = true := by simp [check,important]
    have order := sorted.filter check
    have nodup := (pending_nodup g .mue nd).filter check
    simp only [eq,List.filter_append,clear,List.nil_append,List.filter_cons,p',q',if_true,
      List.filter_nil] at order nodup
    exact not_before_head nodup ne order
  have left (w : Vertex) (wu : (w,u) ∈ Adaptive.pairs g.NODES) : False := by
    have info := Adaptive.pair_sound _ _ _ wu
    exact before w u (fun eq => info.2.2.1 (congrArg Prod.fst eq)) info.2.2.2.1 info.2.2.2.2
      (by simp [pureHyp,der]) (pair_chain_order _ nd w u v wu raw).1
  refine ⟨left,?_⟩
  intro w wv
  by_contra diff
  have generated_tree_properties := Adaptive.pair_sound _ _ _ wv
  have uw := (Adaptive.collision_pair _ u w pair.1 generated_tree_properties.1 (Ne.symm diff)
    (pair.2.2.2.1.trans generated_tree_properties.2.2.2.1.symm) (pair.2.2.2.2.trans generated_tree_properties.2.2.2.2.symm)).resolve_right (left w)
  exact before u w (fun eq => generated_tree_properties.2.2.1 (congrArg Prod.snd eq)) rfl rfl
    (by simp [pureHyp,der]) (pair_siblings_order _ nd u w v uw wv)

theorem Ignored.move (old : Ignored n g skip) (m : MoveMap g h u v)
    (pair : EdgeMapProof.Pair g u v) : Ignored n h skip := by
  intro x hx key
  rw [m.nodes] at hx
  obtain ⟨y,hy,rfl⟩ := List.mem_map.mp hx
  have diff : y ≠ v := bne_iff_ne.mp (List.mem_filter.mp hy).2
  rw [location_formula _ _ pair.form] at key
  have eq : (location u v y).NUMBER = y.NUMBER := by
    by_cases same : y = u
    · rw [same,EdgeMapProof.atLeft];rfl
    · simp [location_point,same,diff]
  rw [eq]
  exact old _ (List.mem_filter.mp hy).1 key

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput Flow Flow.Semantic
open scoped List

def Increasing (g : Graph) : Prop := g.NODES.Pairwise (fun x y => x.NUMBER < y.NUMBER)

def InOrder (n : Nat) (g : Graph) : Prop :=
  ∀ x y, (x,y) ∈ Adaptive.pairs g.NODES → Core n y.FORMULA → y.COLLAPSED = false

def OrderedImages {t : ProofTree} {g : Graph} (n : Nat) (a : Address (ndTreeToGraph t) g) : Prop :=
  ∀ x ∈ (ndTreeToGraph t).NODES, ∀ y ∈ (ndTreeToGraph t).NODES,
    Core n x.FORMULA → x.LEVEL = y.LEVEL → x.FORMULA = y.FORMULA →
    x.NUMBER ≤ y.NUMBER → (a.f x).NUMBER ≤ (a.f y).NUMBER

variable {n k : Nat} {g h : Graph} {u v x y : Vertex} {s : State} {t : ProofTree}
  {a : Address (ndTreeToGraph t) g} {b : Shift g h}

theorem Increasing.move (ord : Increasing g) (m : MoveMap g h u v) : Increasing h := by
  have eq : h.NODES.map Vertex.NUMBER = (g.NODES.filter fun a => a != v).map Vertex.NUMBER := by
    rw [m.nodes,List.map_map]
    apply List.map_congr_left
    intro x hx
    have diff : x ≠ v := bne_iff_ne.mp (List.mem_filter.mp hx).2
    by_cases same : x = u
    · rw [Function.comp_apply,same,EdgeMapProof.atLeft];rfl
    · simp [location_point,diff,same]
  have sorted : (h.NODES.map Vertex.NUMBER).Pairwise (· < ·) := by
    rw [eq,List.pairwise_map]
    exact List.Pairwise.sublist List.filter_sublist ord
  simpa only [Increasing,List.pairwise_map] using sorted

theorem InOrder.move (ord : InOrder n g) (m : MoveMap g h u v) (pair : EdgeMapProof.Pair g u v)
    (first : Core n u.FORMULA → FirstTwo g u v) : InOrder n h := by
  intro i j mem key
  rw [m.nodes] at mem
  obtain ⟨x,y,raw,rfl,rfl⟩ := pairs_map_preimage _ (location u v)
    (Fan.location_level _ _ pair.lev) (location_formula _ _ pair.form) _ _ mem
  rw [location_formula _ _ pair.form] at key
  have diff : y ≠ v := bne_iff_ne.mp (List.mem_filter.mp (Adaptive.pair_sound _ _ _ raw).2.1).2
  have sub : (g.NODES.filter fun x => x != v) <+ g.NODES := List.filter_sublist
  have old := (pairs_sublist sub).subset raw
  have other : y ≠ u := by intro e;subst y;exact (first key).1 _ old
  simpa [location_point,diff,other] using ord _ _ old key

theorem location_bound (lt : u.NUMBER < v.NUMBER) (x : Vertex) :
    (location u v x).NUMBER ≤ x.NUMBER := by
  rw [location_point]
  split
  · rename_i h
    change u.NUMBER ≤ x.NUMBER
    rcases h with rfl|rfl <;> omega
  · exact le_rfl

theorem location_mono (raw : (u,v) ∈ Adaptive.pairs g.NODES)
    (ord : Increasing g) (first : Core n u.FORMULA → FirstTwo g u v)
    (hx : x ∈ g.NODES) (key : Core n x.FORMULA) (lev : x.LEVEL = y.LEVEL)
    (form : x.FORMULA = y.FORMULA) (le : x.NUMBER ≤ y.NUMBER) :
    (location u v x).NUMBER ≤ (location u v y).NUMBER := by
  have hu := Adaptive.pair_sound _ _ _ raw
  have lt := number_lt_of_pair ord raw
  by_cases nv : y = v
  · subst y
    rw [EdgeMapProof.atRight]
    have ku : Core n u.FORMULA := by rw [hu.2.2.2.2,←form];exact key
    by_cases nu : x = v
    · rw [nu,EdgeMapProof.atRight]
    have old := (Adaptive.collision_pair _ x v hx hu.2.1 nu lev form).resolve_right
      (fun rev => Nat.not_lt.mpr le (number_lt_of_pair ord rev))
    rw [(first ku).2 x old,EdgeMapProof.atLeft]
  · have keep : (location u v y).NUMBER = y.NUMBER := by
      by_cases same : y = u
      · rw [same,EdgeMapProof.atLeft];rfl
      · simp [location_point,nv,same]
    rw [keep];exact (location_bound lt x).trans le

theorem OrderedImages.move (prior : OrderedImages n a) (raw : (u,v) ∈ Adaptive.pairs g.NODES)
    (ord : Increasing g) (first : Core n u.FORMULA → FirstTwo g u v)
    (loc : b.f = location u v) (ok : Compatible a b) : OrderedImages n (a.advance b ok) := by
  intro x hx y hy key lev form le
  change (b.f (a.f x)).NUMBER ≤ (b.f (a.f y)).NUMBER
  rw [loc]
  exact location_mono raw ord first (a.cover.nodes _ hx) (by rwa [a.cover.form])
    (by rw [a.cover.level,a.cover.level,lev]) (by rw [a.cover.form,a.cover.form,form])
    (prior x hx y hy key lev form le)

end DLDS.NonHamiltonicity.RulesAlone
