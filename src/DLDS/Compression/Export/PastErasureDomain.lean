import Mathlib.Tactic.Linarith
import DLDS.Compression.Export.PastErasure
import DLDS.Flow.OccurrenceCover.GeneratorClosure
import DLDS.NonHamiltonicity.ContextClosure

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.PastErasure

theorem eraseDups_map_on (d : Graph) (unique : NumberUnique d) (xs : List Vertex)
    (supported : ∀ v ∈ xs, v ∈ d.NODES) :
    (xs.map vertex).eraseDups = xs.eraseDups.map vertex := by
  cases hxs : xs with
  | nil => rfl
  | cons x rest =>
      simp only [List.map_cons,List.eraseDups_cons]
      have filter : ((rest.map vertex).filter fun y => !(y == vertex x)) =
          (rest.filter fun y => !(y == x)).map vertex := by
        apply filter_map_on
        intro y hy
        rw [vertex_beq d unique (supported y (by simp [hxs,hy])) (supported x (by simp [hxs]))]
      rw [filter,eraseDups_map_on d unique _ (by
        intro y hy
        exact supported y (by rw [hxs]; exact List.mem_cons_of_mem x (List.mem_filter.mp hy).1))]
termination_by xs.length
decreasing_by
  simp_wf
  simp only [hxs,List.length_cons]
  have h := List.length_filter_le (fun y : Vertex => !(y == x)) rest
  omega

theorem predecessors (d : Graph) (unique : NumberUnique d) (support : GraphSupported d)
    (v : Vertex) (hv : v ∈ d.NODES) :
    predsOf (graph d) (vertex v) = (predsOf d v).map vertex := by
  have inc := incoming d unique support v hv
  rw [incoming_eq_filter,incoming_eq_filter] at inc
  unfold predsOf
  rw [inc,List.map_map]
  simpa only [List.map_map,Function.comp_def] using
    eraseDups_map_on d unique ((d.EDGES.filter fun e => decide (e.END=v)).map Deduction.START) (by
      intro w hw
      obtain ⟨e,he,rfl⟩ := List.mem_map.mp hw
      exact (support.1 e (List.mem_filter.mp he).1).1)

theorem pairs (d : Graph) (unique : NumberUnique d) (support : GraphSupported d)
    (v : Vertex) (hv : v ∈ d.NODES) :
    elimPairsAt (graph d) (vertex v) = (elimPairsAt d v).map (fun p => (vertex p.1,vertex p.2)) := by
  simp only [elimPairsAt,predecessors d unique support v hv,List.flatMap_map,List.map_flatMap]
  apply List.flatMap_congr
  intro u hu
  simp only [Function.comp_def,List.filterMap_map,List.map_filterMap]
  apply List.filterMap_congr
  intro w hw
  simp only [vertex_formula]
  split <;> rfl

theorem shape_elim (d : Graph) (unique : NumberUnique d) (support : GraphSupported d)
    (v : Vertex) (hv : v ∈ d.NODES) : nodeElimShapeWideB (graph d) (vertex v) = nodeElimShapeWideB d v := by
  simp only [nodeElimShapeWideB,vertex_hyp,predecessors d unique support v hv,
    pairs d unique support v hv,List.isEmpty_map]

theorem shape_intro (d : Graph) (unique : NumberUnique d) (support : GraphSupported d)
    (v : Vertex) (hv : v ∈ d.NODES) : nodeIntroShapeB (graph d) (vertex v) = nodeIntroShapeB d v := by
  simp only [nodeIntroShapeB,vertex_hyp,vertex_formula,incoming d unique support v hv,
    pairs d unique support v hv,List.isEmpty_map]
  cases Graph.neighborhood.incoming v d with
  | nil => rfl
  | cons e es => cases es <;> cases v.FORMULA <;> rfl

theorem shape_multi (d : Graph) (unique : NumberUnique d) (support : GraphSupported d)
    (v : Vertex) (hv : v ∈ d.NODES) : DLDS.Flow.OnGraph.multiIntroShapeB (graph d) (vertex v) = DLDS.Flow.OnGraph.multiIntroShapeB d v := by
  simp only [DLDS.Flow.OnGraph.multiIntroShapeB,vertex_hyp,vertex_formula,incoming d unique support v hv,
    pairs d unique support v hv,List.isEmpty_map,List.length_map,List.all_map]
  cases v.FORMULA <;> rfl


theorem leveled (d : Graph) : _root_.DLDS.Flow.UnitLevels (graph d) ↔ _root_.DLDS.Flow.UnitLevels d := by
  simp only [_root_.DLDS.Flow.UnitLevels,graph,List.forall_mem_map]
  rfl


end DLDS.Flow.PastErasure

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.GridCertificateSoundness
namespace DLDS.Flow.PastErasure


theorem tree_binary_bound (t : DLDS.NaturalDeduction.Tree) : t.nodeCount+1 ≤ 2^(t.height+1) := by
  induction t with
  | hyp a => simp [DLDS.NaturalDeduction.Tree.nodeCount,DLDS.NaturalDeduction.Tree.height]
  | intro a b child ih =>
      simp only [DLDS.NaturalDeduction.Tree.nodeCount,DLDS.NaturalDeduction.Tree.height,pow_succ]
      rw [pow_succ] at ih
      nlinarith
  | elim a b major minor ih jh =>
      have hm : 2^(major.height+1) ≤ 2^(max major.height minor.height+1) := Nat.pow_le_pow_right (by decide) (by omega)
      have hn : 2^(minor.height+1) ≤ 2^(max major.height minor.height+1) := Nat.pow_le_pow_right (by decide) (by omega)
      simp only [DLDS.NaturalDeduction.Tree.nodeCount,DLDS.NaturalDeduction.Tree.height]
      rw [pow_succ]
      omega


end DLDS.Flow.PastErasure

end
section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
namespace DLDS.Size.SharingFamily

/-- Unary atom names make both distinctness and name payload explicit. -/
def atom (k : Nat) : Formula := .atom (String.ofList (List.replicate (k+1) 'a'))
def function (k : Nat) : Formula := atom k >> (atom k >> atom (k+1))
def body : Nat → DLDS.NaturalDeduction.Tree
  | 0 => .hyp (atom 0)
  | k+1 => .elim (atom k) (atom (k+1))
      (.elim (atom k) (atom k >> atom (k+1)) (.hyp (function k)) (body k)) (body k)
/-- Closes the dependencies of the recursively constructed sharing-family body at the given index. -/
def tree (k : Nat) : DLDS.NaturalDeduction.Tree := closeDependencies (body k)

theorem conclusion (k : Nat) : (body k).conclusion = atom k := by cases k <;> rfl
theorem formed (k : Nat) : (body k).wellFormedB = true := by
  induction k with
  | zero => rfl
  | succ k ih =>
      simp [body,DLDS.NaturalDeduction.Tree.wellFormedB,DLDS.NaturalDeduction.Tree.conclusion,function,ih]
      exact conclusion k
theorem nodes (k : Nat) : (body k).nodeCount + 3 = 4*2^k := by
  induction k with
  | zero => rfl
  | succ k ih => simp only [body,DLDS.NaturalDeduction.Tree.nodeCount,pow_succ]; omega
theorem height (k : Nat) : (body k).height = 2*k := by
  induction k with
  | zero => rfl
  | succ k ih => simp only [body,DLDS.NaturalDeduction.Tree.height,ih]; omega
theorem closed_formed (k : Nat) : (tree k).wellFormedB = true := closeDependencies_wellFormed _ (formed k)
theorem closed (k : Nat) : (tree k).dependencies = [] := closeDependencies_closed _
theorem open_body (k : Nat) : (body k).dependencies ≠ [] :=
  DLDS.Flow.AuthorizedGeneratorClosure.atomic_body_open _ (formed k) _ (conclusion k)

end DLDS.Size.SharingFamily

end
