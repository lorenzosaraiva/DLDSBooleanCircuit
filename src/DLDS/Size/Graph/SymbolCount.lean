import DLDS.Flow.Routes.RouteFlow.Model
import DLDS.Flow.Grid.NaturalDeduction.GridDerivations
import DLDS.Search.Circuit.GraphSize

 

open DLDS.Flow.Semantic DLDS.Flow.Routes
namespace DLDS.Size.GraphSymbolSize

def h (d : Graph) : Nat := (d.NODES.map Vertex.LEVEL).foldr max 0
def m (d : Graph) : Nat := (d.NODES.map Vertex.FORMULA).eraseDups.length
def wmax (d : Graph) : Nat := (d.PATHS.map fun a => a.COLOURS.length).foldr max 0
/-- Counts one symbol per vertex, a base cost and dependency-label cost per deduction, and two endpoint symbols plus the colour-word length per ancestral record. -/
def _root_.DLDS.Size.graphSize (d : Graph) : Nat := d.NODES.length +
  (d.EDGES.map fun e => 3 + if e.DEPENDENCY = [] then 1 else m d).sum +
  (d.PATHS.map fun a => 2 + a.COLOURS.length).sum
def Roles (d : Graph) : Prop := ∀ u ∈ d.NODES, ∀ v ∈ d.NODES,
  u.LEVEL = v.LEVEL → u.FORMULA = v.FORMULA → u = v
def SparseWords (d : Graph) : Prop := ∀ a ∈ d.PATHS,
  (a.COLOURS.filter (· != 0)).length ≤ 1 ∧ ∀ c ∈ a.COLOURS, c ≤ 2

theorem le_maximum (xs : List Nat) (x : Nat) (member : x ∈ xs) :
    x ≤ xs.foldr max 0 := by
  induction xs with
  | nil => contradiction
  | cons a xs ih =>
    rcases List.mem_cons.mp member with rfl | tail
    · exact Nat.le_max_left _ _
    · exact (ih tail).trans (Nat.le_max_right _ _)

theorem level_le (d : Graph) (v : Vertex) (member : v ∈ d.NODES) : v.LEVEL ≤ h d :=
  le_maximum _ _ (List.mem_map.mpr ⟨v,member,rfl⟩)

theorem word_le (d : Graph) (a : Ancestral) (member : a ∈ d.PATHS) : a.COLOURS.length ≤ wmax d :=
  le_maximum _ _ (List.mem_map.mpr ⟨a,member,rfl⟩)

/-- Length needs absence of duplicate list entries in addition to vertex separation. -/
theorem nodes_bound (d : Graph) (nodup : d.NODES.Nodup) (separated : Roles d) :
    d.NODES.length ≤ (h d + 1) * m d := by
  classical
  have bound : d.NODES.toFinset.card ≤
      ((Finset.range (h d + 1)) ×ˢ (d.NODES.map Vertex.FORMULA).toFinset).card := by
    apply Finset.card_le_card_of_injOn (fun v : Vertex => (v.LEVEL,v.FORMULA))
    · intro v hv
      have listed := List.mem_toFinset.mp hv
      exact Finset.mem_product.mpr ⟨Finset.mem_range.mpr (by dsimp only; have := level_le d v listed; omega),
        List.mem_toFinset.mpr (List.mem_map.mpr ⟨v,listed,rfl⟩)⟩
    · intro u hu v hv eq
      exact separated u (List.mem_toFinset.mp hu) v (List.mem_toFinset.mp hv)
        (congrArg Prod.fst eq) (congrArg Prod.snd eq)
  have card : (d.NODES.map Vertex.FORMULA).toFinset.card = m d := by
    unfold m
    rw [← List.toFinset_card_of_nodup (DLDS.Flow.Semantic.List.eraseDups_nodup' _)]
    congr 1
    ext x
    simp
  simpa only [List.toFinset_card_of_nodup nodup,Finset.card_product,Finset.card_range,card] using bound


/-- Valid also on an empty node list with dangling deductions. -/
theorem deductionSize_bound_total (d : Graph) : _root_.DLDS.Size.graphSize d ≤ d.NODES.length +
    d.EDGES.length * (3 + max 1 (m d)) + d.PATHS.length * (2 + wmax d) := by
  have edges := DLDS.Search.Circuit.sum_map_bound d.EDGES
    (fun e => 3 + if e.DEPENDENCY = [] then 1 else m d) (3 + max 1 (m d)) (by
      intro e he; dsimp only; split <;> omega)
  have paths := DLDS.Search.Circuit.sum_map_bound d.PATHS
    (fun a => 2 + a.COLOURS.length) (2 + wmax d) (by
      intro a ha; dsimp only; have := word_le d a ha; omega)
  unfold _root_.DLDS.Size.graphSize
  omega


theorem maximum_le (xs : List Nat) (B : Nat) (bound : ∀ x ∈ xs, x ≤ B) :
    xs.foldr max 0 ≤ B := by
  induction xs with
  | nil => exact Nat.zero_le _
  | cons x xs ih =>
    exact max_le (bound x (by simp)) (ih (fun y hy => bound y (by simp [hy])))

theorem wmax_le (d : Graph) (B : Nat) (bound : ∀ a ∈ d.PATHS, a.COLOURS.length ≤ B) :
    wmax d ≤ B := by
  apply maximum_le
  intro n hn
  obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hn
  exact bound a ha


/-- All words of length at most n, over 0/1/2, with at most one nonzero symbol. -/
def sparseSpace : Nat → List ColourPath
  | 0 => [[]]
  | n+1 => [] :: ((sparseSpace n).map (0 :: ·) ++
      [1,2].flatMap fun c => (List.range (n+1)).map fun j => c :: List.replicate j 0)

theorem sparseSpace_length (n : Nat) : (sparseSpace n).length = (n+1)^2 := by
  induction n with
  | zero => simp [sparseSpace]
  | succ n ih => simp [sparseSpace,List.length_flatMap,ih]; ring

theorem zero_word (w : ColourPath) (zero : ∀ c ∈ w, c = 0) :
    w = List.replicate w.length 0 := by
  induction w with
  | nil => rfl
  | cons c tail ih =>
    have head := zero c (by simp)
    have rest := ih (fun x hx => zero x (by simp [hx]))
    simpa only [List.length_cons,List.replicate_succ,head] using congrArg (List.cons 0) rest

theorem sparseSpace_member (n : Nat) (w : ColourPath) (length : w.length ≤ n)
    (sparse : (w.filter (· != 0)).length ≤ 1) (colours : ∀ c ∈ w, c ≤ 2) :
    w ∈ sparseSpace n := by
  induction n generalizing w with
  | zero => cases w <;> simp_all [sparseSpace]
  | succ n ih =>
    cases w with
    | nil => simp [sparseSpace]
    | cons c tail =>
      apply List.mem_cons_of_mem
      apply List.mem_append.mpr
      by_cases head : c = 0
      · left
        subst c
        apply List.mem_map.mpr
        refine ⟨tail,ih tail (by simpa using Nat.le_of_succ_le_succ length) ?_ ?_,rfl⟩
        · simpa using sparse
        · exact fun c hc => colours c (by simp [hc])
      · right
        have nonzero : (c != 0) = true := by simpa using head
        have empty : (tail.filter (· != 0)).length = 0 := by
          simp only [List.filter_cons,nonzero,↓reduceIte,List.length_cons] at sparse
          omega
        have allzero : ∀ x ∈ tail, x = 0 := by
          intro x hx
          by_contra hn
          have member : x ∈ tail.filter (· != 0) := List.mem_filter.mpr ⟨hx,by simpa using hn⟩
          have positive := List.length_pos_of_mem member
          omega
        apply List.mem_flatMap.mpr
        refine ⟨c,?_,List.mem_map.mpr ⟨tail.length,?_,?_⟩⟩
        · have hc := colours c (by simp)
          simp only [List.mem_cons,List.mem_singleton]
          omega
        · exact List.mem_range.mpr (by simp only [List.length_cons] at length; omega)
        · rw [← zero_word tail allzero]

def sparseAncestors (d : Graph) (n : Nat) : List Ancestral :=
  d.NODES.flatMap fun s => d.NODES.flatMap fun t =>
    (sparseSpace n).map fun w => path s t w

theorem sparseAncestors_length (d : Graph) (n : Nat) :
    (sparseAncestors d n).length = d.NODES.length^2*(n+1)^2 := by
  simp [sparseAncestors,List.length_flatMap,sparseSpace_length,pow_two,Nat.mul_assoc]

theorem ancestors_bound_sparse (d : Graph) (n : Nat) (nodup : d.PATHS.Nodup)
    (supported : ∀ a ∈ d.PATHS, a.START ∈ d.NODES ∧ a.END ∈ d.NODES)
    (sparse : SparseWords d) (length : ∀ a ∈ d.PATHS, a.COLOURS.length ≤ n) :
    d.PATHS.length ≤ d.NODES.length^2*(n+1)^2 := by
  have included : d.PATHS.toFinset ⊆ (sparseAncestors d n).toFinset := by
    intro a ha
    have listed := List.mem_toFinset.mp ha
    have ends := supported a listed
    apply List.mem_toFinset.mpr
    apply List.mem_flatMap.mpr
    refine ⟨a.START,ends.1,List.mem_flatMap.mpr ⟨a.END,ends.2,?_⟩⟩
    apply List.mem_map.mpr
    refine ⟨a.COLOURS,sparseSpace_member n _ (length a listed) (sparse a listed).1 (sparse a listed).2,?_⟩
    cases a
    rfl
  calc
    d.PATHS.length = d.PATHS.toFinset.card := (List.toFinset_card_of_nodup nodup).symm
    _ ≤ (sparseAncestors d n).toFinset.card := Finset.card_le_card included
    _ ≤ (sparseAncestors d n).length := List.toFinset_card_le _
    _ = _ := sparseAncestors_length d n

end DLDS.Size.GraphSymbolSize
