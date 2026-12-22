import DLDS.Flow.Grid.RouteCorrespondence

 

section
namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic.BranchingGrid DLDS.Flow.GridCertificateSoundness

def takeAssignment {n h K : Nat} (a : OccurrenceAssignment n h K)
    (j : Nat) (bound : j ≤ h) : OccurrenceAssignment n j K :=
  fun row => a (Fin.castLE bound row)

def prefixMarkedB (fs : List Formula) (goal : Formula) (h K : Nat)
    (a : OccurrenceAssignment fs.length h K) : Bool :=
  (List.finRange (h+1)).any fun j =>
    occurrenceMarkedB fs goal j.val K (takeAssignment a j.val (Nat.le_of_lt_succ j.isLt))

theorem prefixMarked_iff (fs : List Formula) (goal : Formula) (h K : Nat)
    (a : OccurrenceAssignment fs.length h K) :
    prefixMarkedB fs goal h K a = true ↔
      ∃ (j : Nat) (bound : j ≤ h),
        occurrenceMarkedB fs goal j K (takeAssignment a j bound) = true := by
  simp only [prefixMarkedB, List.any_eq_true, List.mem_finRange, true_and]
  constructor
  · rintro ⟨j, marked⟩
    exact ⟨j.val, Nat.le_of_lt_succ j.isLt, marked⟩
  · rintro ⟨j, bound, marked⟩
    exact ⟨⟨j, Nat.lt_succ_of_le bound⟩, marked⟩

@[simp] theorem takeAssignment_self {n h K : Nat} (a : OccurrenceAssignment n h K) :
    takeAssignment a h (Nat.le_refl h) = a := by
  funext row; rfl

theorem prefixMarked_of_marked (fs : List Formula) (goal : Formula) (h K : Nat)
    (a : OccurrenceAssignment fs.length h K)
    (marked : occurrenceMarkedB fs goal h K a = true) :
    prefixMarkedB fs goal h K a = true :=
  (prefixMarked_iff fs goal h K a).mpr ⟨h, Nat.le_refl h, by simpa using marked⟩


theorem prefixMarked_dimensions (goal : Formula) (derivation : DLDS.NaturalDeduction.Derives [] goal) :
    ∃ tree : DLDS.NaturalDeduction.Tree,
      tree.wellFormedB = true ∧ tree.conclusion = goal ∧ tree.dependencies = [] ∧
      prefixMarkedB tree.formulas goal tree.nodeCount (tree.formulas.length+tree.nodeCount)
        (encodeCertifiedNDTree tree.formulas tree (DLDS.Flow.FlowBranchingGridBridge.treeFormulaCoverage tree)) = true := by
  obtain ⟨tree, wf, conclusion, support⟩ := derives_has_finite_tree derivation
  have closed : tree.dependencies = [] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro f hf
    have := support f hf
    simp at this
  refine ⟨tree,wf,conclusion,closed,?_⟩
  apply prefixMarked_of_marked
  rw [← conclusion]
  exact occurrenceMarked_complete tree.formulas tree
    (DLDS.Flow.FlowBranchingGridBridge.treeFormulaCoverage tree) wf closed

def padAssignment {n j K : Nat} (a : OccurrenceAssignment n j K)
    (h : Nat) (_bound : j ≤ h) : OccurrenceAssignment n h K :=
  fun row => if inside : row.val < j then a ⟨row.val, inside⟩ else .idle

@[simp] theorem take_padAssignment {n j K h : Nat} (a : OccurrenceAssignment n j K)
    (bound : j ≤ h) :
    takeAssignment (padAssignment a h bound) j bound = a := by
  funext row
  simp [takeAssignment, padAssignment, row.isLt]


end DLDS.ProofSearch.GridSearch

end
section
namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic.BranchingGrid


def suffixRow {h j : Nat} (bound : j ≤ h) (r : Fin (h-j)) : Fin h :=
  ⟨j+r.val, by have := r.isLt; omega⟩


theorem prefixMarked_agree (fs : List Formula) (goal : Formula) (h K j : Nat)
    (bound : j ≤ h) (a b : OccurrenceAssignment fs.length h K)
    (marked : occurrenceMarkedB fs goal j K (takeAssignment a j bound) = true)
    (agree : takeAssignment b j bound = takeAssignment a j bound) :
    prefixMarkedB fs goal h K b = true := by
  apply (prefixMarked_iff fs goal h K b).mpr
  exact ⟨j,bound,agree ▸ marked⟩


end DLDS.ProofSearch.GridSearch

end
