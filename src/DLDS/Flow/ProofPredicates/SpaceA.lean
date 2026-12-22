import DLDS.Flow.Routes.ProofSearchWitnesses

 


open DLDS.Flow.Semantic

namespace DLDS.ProofSearch.GridSearch.LevelAssignments

/-- The height parameter used by `buildGridFromDLDS`. -/
def levelBound (d : Graph) : Nat :=
  (d.NODES.map (·.LEVEL)).foldl max 0


/-- The corrected Space A marker, presented directly as a function of the formula universe, goal formula, and height allowance. -/
def markedB (formulas : List Formula) (goal : Formula) (height : Nat)
    (paths : PathInput) : Bool :=
  DLDS.ProofSearch.GridSearch.InstructionAlphabet.markedBFor formulas goal
    (DLDS.ProofSearch.GridSearch.InstructionAlphabet.alphabetFor formulas) height paths

def Marked (formulas : List Formula) (goal : Formula) (height : Nat)
    (paths : PathInput) : Prop :=
  markedB formulas goal height paths = true

/-- Acceptance of a fixed path assignment is a property of the formula
universe, goal, and height alone. -/
theorem marked_eq_of_universe_height_eq
    {formulas1 formulas2 : List Formula} {height1 height2 : Nat}
    (sameFormulas : formulas1 = formulas2)
    (sameHeight : height1 = height2)
    (goal : Formula) (paths : PathInput) :
    markedB formulas1 goal height1 paths =
      markedB formulas2 goal height2 paths := by
  subst formulas2
  subst height2
  rfl

/-- Graph-indexed form of `marked_eq_of_universe_height_eq`. -/
theorem marked_from_DLDS_iff
    {d1 d2 : Graph}
    (formulaUniverse : buildFormulas d1 = buildFormulas d2)
    (height : levelBound d1 = levelBound d2)
    (goal : Formula) (paths : PathInput) :
    Marked (buildFormulas d1) goal (levelBound d1) paths ↔
      Marked (buildFormulas d2) goal (levelBound d2) paths := by
  simp only [Marked]
  rw [marked_eq_of_universe_height_eq formulaUniverse height goal paths]

/-- Consequently, no marked path can distinguish two such DLDSs. -/
theorem no_marked_path_distinguishes
    {d1 d2 : Graph}
    (formulaUniverse : buildFormulas d1 = buildFormulas d2)
    (height : levelBound d1 = levelBound d2)
    (goal : Formula) :
    ¬ ∃ paths : PathInput,
      Marked (buildFormulas d1) goal (levelBound d1) paths ≠
        Marked (buildFormulas d2) goal (levelBound d2) paths := by
  intro distinguishes
  obtain ⟨paths, different⟩ := distinguishes
  exact different (propext
    (marked_from_DLDS_iff formulaUniverse height goal paths))





end DLDS.ProofSearch.GridSearch.LevelAssignments

 

open DLDS.Flow.Semantic


namespace DLDS.Flow.ValidOnGraph


end DLDS.Flow.ValidOnGraph
