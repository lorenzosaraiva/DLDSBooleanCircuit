import DLDS.Size.Limits.GraphAcceptance.ReadingPorts
import DLDS.Flow.OccurrenceCover.Flow.Export
import DLDS.Search.Circuit.GraphSize

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.ProductionRows.Export
set_option maxHeartbeats 4000000


def inputs (d : Graph) (v : Vertex) : List (Use Vertex) :=
  (Graph.neighborhood.incoming v d).map _root_.DLDS.Flow.DerivedProductions.portOf
def pool (d : Graph) (v : Vertex) : List (Seed Vertex) :=
  .plain :: ((d.PATHS.filter fun a => a.END == v).map fun a => .addressed a.START a.COLOURS)
def seedChoices (d : Graph) (v : Vertex) : List (List (Seed Vertex)) :=
  [] :: (pool d v).map (fun s => [s])
def keys (d : Graph) (v : Vertex) : List Production :=
  [.hyp []] ++
  (match v.FORMULA with
    | .atom _ => []
    | .implication a _ => (inputs d v).map fun u => .intro a u []) ++
  (inputs d v).flatMap fun m => (inputs d v).map fun n => .elim m n []
def universeAt (d : Graph) (v : Vertex) : ProductionEntries :=
  (keys d v).flatMap fun k => (seedChoices d v).map fun seeds => (v,withSeeds k seeds)
def catalogue (d : Graph) : ProductionEntries := d.NODES.flatMap (universeAt d)

/-- Stable graph-relative order; seed and table input ordering disappears. Only atoms of fully authorized input entries are selected. -/
def canonical (d : Graph) (productionList : ProductionEntries) : ProductionEntries :=
  (catalogue d).eraseDups.filter fun e => (normalize d productionList).contains e

def Located (d : Graph) (productionList : ProductionEntries) : Prop := ∀ v p, (v,p) ∈ productionList → v ∈ d.NODES

theorem input_mem (d : Graph) (v : Vertex) (u : Use Vertex)
    (h : u.edge id v ∈ Graph.neighborhood.incoming v d) : u ∈ inputs d v := by
  apply List.mem_map.mpr
  exact ⟨u.edge id v,h,by cases u; rfl⟩

theorem pool_mem (d : Graph) (v : Vertex) (s : Seed Vertex)
    (h : seedBoundB d v s = true) : s ∈ pool d v := by
  cases s with
  | plain => simp [pool]
  | addressed start word =>
    have hp : path start v word ∈ d.PATHS := by simpa [seedBoundB] using h
    simp only [pool, List.mem_cons, List.mem_map, List.mem_filter]
    exact Or.inr ⟨path start v word, ⟨hp,by simp⟩,rfl⟩

theorem key_mem (d : Graph) (v : Vertex) (p : Production)
    (h : authorizedB d v p = true) : withSeeds p [] ∈ keys d v := by
  have parts := h
  simp only [authorizedB, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at parts
  cases p with
  | hyp seeds => simp [keys,withSeeds]
  | intro a u seeds =>
    have form : v.FORMULA = a >> u.port.FORMULA := by simpa [typedB] using parts.1.1
    have hu : u ∈ inputs d v := input_mem d v u (parts.1.2 u (by simp [Rule.inputs]))
    simp [keys,withSeeds,form,hu]
  | elim m n seeds =>
    have hm := input_mem d v m (parts.1.2 m (by simp [Rule.inputs]))
    have hn := input_mem d v n (parts.1.2 n (by simp [Rule.inputs]))
    simp only [keys,withSeeds,List.mem_append,List.mem_flatMap,List.mem_map]
    exact Or.inr ⟨m,hm,n,hn,rfl⟩

theorem atom_in_universe (d : Graph) (v : Vertex) (p q : Production)
    (located : v ∈ d.NODES) (h : authorizedB d v p = true) (hq : q ∈ atoms p) :
    (v,q) ∈ catalogue d := by
  apply List.mem_flatMap.mpr
  refine ⟨v,located,?_⟩
  apply List.mem_flatMap.mpr
  refine ⟨withSeeds p [],key_mem d v p h,?_⟩
  have seeds : ∀ s ∈ p.seeds, s ∈ pool d v := by
    intro s hs
    have check := h
    simp only [authorizedB,Bool.and_eq_true] at check
    exact pool_mem d v s (List.all_eq_true.mp check.2 s hs)
  cases p <;> simp only [atoms,withSeeds,Rule.seeds,List.nil_append,
    List.mem_append,List.mem_singleton,List.mem_map] at hq seeds ⊢
  all_goals
    first
    | obtain ⟨s,hs,rfl⟩ := hq
      exact ⟨[s],by simp [seedChoices,seeds s hs],rfl⟩
    | rcases hq with rfl | ⟨s,hs,rfl⟩
      · exact ⟨[],by simp [seedChoices],rfl⟩
      · exact ⟨[s],by simp [seedChoices,seeds s hs],rfl⟩

theorem normalize_subset_universe (d : Graph) (productionList : ProductionEntries) (h : Located d productionList) :
    normalize d productionList ⊆ catalogue d := by
  rintro ⟨v,q⟩ member
  simp only [normalize,splitProductions,List.mem_eraseDups,List.mem_flatMap] at member
  obtain ⟨⟨u,p⟩,hp,hq⟩ := member
  split at hq
  · rename_i permitted
    obtain ⟨q',ha,eq⟩ := List.mem_map.mp hq
    cases eq
    exact atom_in_universe d u p q (h u p hp) permitted ha
  · contradiction

theorem canonical_members (d : Graph) (productionList : ProductionEntries) (h : Located d productionList) (e) :
    e ∈ canonical d productionList ↔ e ∈ normalize d productionList := by
  simp only [canonical,List.mem_filter,List.mem_eraseDups,List.contains_iff_mem]
  exact ⟨And.right,fun he => ⟨normalize_subset_universe d productionList h he,he⟩⟩

theorem canonical_evaluate (d : Graph) (productionList : ProductionEntries) (h : Located d productionList) : ∀ fuel v r,
    r ∈ evaluate (canonical d productionList) d fuel v ↔ r ∈ evaluate productionList d fuel v := by
  intro fuel
  induction fuel with
  | zero => intro v r; rfl
  | succ n ih =>
    intro v r
    change r ∈ step (canonical d productionList) d _ v ↔ r ∈ step productionList d _ v
    rw [productionList_step_setEq d _ _ (canonical_members d productionList h),normalize_step]
    exact step_prior_setEq _ _ _ _ ih _ _


theorem flat_length_bound (xs : List α) (f : α → List β) (bound : Nat)
    (h : ∀ x ∈ xs, (f x).length ≤ bound) : (xs.flatMap f).length ≤ xs.length * bound := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have hx := h x (by simp)
    have ht := ih (fun y hy => h y (by simp [hy]))
    simp only [List.flatMap_cons,List.length_append,List.length_cons]
    nlinarith

theorem keys_bound (d : Graph) (v : Vertex) :
    (keys d v).length ≤ 1 + (inputs d v).length + (inputs d v).length ^ 2 := by
  have pairs := flat_length_bound (inputs d v)
    (fun m => (inputs d v).map fun n => Rule.elim m n []) (inputs d v).length
    (fun _ _ => by simp)
  unfold keys
  cases v.FORMULA <;> simp only [List.length_append,List.length_singleton,List.length_nil,List.length_map]
  all_goals nlinarith

theorem seedChoices_bound (d : Graph) (v : Vertex) :
    (seedChoices d v).length ≤ d.PATHS.length + 2 := by
  have h := List.length_filter_le (fun a : Ancestral => a.END == v) d.PATHS
  simpa only [seedChoices,pool,List.length_cons,List.length_map,List.length_nil] using
    (show ((d.PATHS.filter fun a => a.END == v).length + 1) + 1 ≤ d.PATHS.length + 2 by omega)

/-- Count of entries including the seed-to-production association. Every
entry has at most two premise slots and at most one seed. -/
theorem canonical_length_bound (d : Graph) (productionList : ProductionEntries) :
    (canonical d productionList).length ≤
      (d.NODES.map fun v =>
        (1 + (inputs d v).length + (inputs d v).length ^ 2) * (d.PATHS.length + 2)).sum := by
  have first : (canonical d productionList).length ≤ (catalogue d).length :=
    (List.length_filter_le _ _).trans (DLDS.Search.Circuit.eraseDups_length_le _)
  apply first.trans
  unfold catalogue
  induction d.NODES with
  | nil => simp
  | cons v vs ih =>
    have hv := flat_length_bound (keys d v)
      (fun k => (seedChoices d v).map fun seeds => (v,withSeeds k seeds))
      (d.PATHS.length + 2) (fun _ _ => by simpa using seedChoices_bound d v)
    have hk := Nat.mul_le_mul_right (d.PATHS.length + 2) (keys_bound d v)
    simp only [List.flatMap_cons,List.length_append,List.map_cons,List.sum_cons]
    exact Nat.add_le_add (hv.trans hk) ih

theorem canonical_slots (d : Graph) (productionList : ProductionEntries) (entry : Vertex × Production)
    (h : entry ∈ canonical d productionList) : entry.2.inputs.length ≤ 2 ∧ entry.2.seeds.length ≤ 1 := by
  have hu := (List.mem_filter.mp h).1
  rw [List.mem_eraseDups] at hu
  obtain ⟨v,hv,hk⟩ := List.mem_flatMap.mp hu
  obtain ⟨k,hkey,mapped⟩ := List.mem_flatMap.mp hk
  obtain ⟨seeds,hseeds,heq⟩ := List.mem_map.mp mapped
  subst entry
  have len : seeds.length ≤ 1 := by
    simp only [seedChoices,List.mem_cons,List.mem_map] at hseeds
    rcases hseeds with empty | ⟨s,_,single⟩
    · rw [empty]; simp
    · rw [← single]; simp
  cases k <;> simpa [withSeeds,Rule.inputs,Rule.seeds] using len


end DLDS.Flow.ProductionRows.Export

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.ProductionRows.Export
set_option maxHeartbeats 4000000

theorem input_length_bound (d : Graph) (v : Vertex) :
    (inputs d v).length ≤ d.EDGES.length := by
  unfold inputs
  rw [List.length_map,DLDS.Flow.Routes.incoming_eq_filter]
  exact List.length_filter_le ..

theorem canonical_polynomial_entries (d : Graph) (productionList : ProductionEntries) :
    (canonical d productionList).length ≤
      d.NODES.length * (1 + d.EDGES.length + d.EDGES.length ^ 2) * (d.PATHS.length + 2) := by
  apply (canonical_length_bound d productionList).trans
  have h := DLDS.Search.Circuit.sum_map_bound d.NODES
    (fun v => (1 + (inputs d v).length + (inputs d v).length ^ 2) * (d.PATHS.length + 2))
    ((1 + d.EDGES.length + d.EDGES.length ^ 2) * (d.PATHS.length + 2)) (by
      intro v _
      apply Nat.mul_le_mul_right
      have hi := input_length_bound d v
      nlinarith)
  simpa only [Nat.mul_assoc] using h


end DLDS.Flow.ProductionRows.Export

end
