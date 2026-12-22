import DLDS.Flow.Grid.BranchingCompleteness
import DLDS.NonHamiltonicity.ContextBridge

 

open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional
namespace DLDS.NonHamiltonicity.GraphProof

def position (i v : Nat) : Formula := x canonicalNames i v
def result : Formula := q canonicalNames
def totality (i : Nat) : Formula := orx canonicalNames i
def choices (i : Nat) (vs : List Nat) : Formula := casesFormula canonicalNames i vs

def applyCases (i : Nat) : List Nat → DLDS.NaturalDeduction.Tree → (Nat → DLDS.NaturalDeduction.Tree) → DLDS.NaturalDeduction.Tree
  | [], major, _ => .elim (totality i) result major (.hyp (totality i))
  | v :: vs, major, branches =>
      applyCases i vs (.elim (position i v >> result) (choices i vs) major (branches v)) branches

def caseTree (i : Nat) (vs : List Nat) (branches : Nat → DLDS.NaturalDeduction.Tree) : DLDS.NaturalDeduction.Tree :=
  applyCases i vs (.hyp (choices i vs)) branches

theorem applyCases_conclusion (i : Nat) (vs : List Nat) (major : DLDS.NaturalDeduction.Tree)
    (branches : Nat → DLDS.NaturalDeduction.Tree) : (applyCases i vs major branches).conclusion=result := by
  induction vs generalizing major with
  | nil => rfl
  | cons v vs ih => exact ih _

theorem caseTree_conclusion (i : Nat) (vs : List Nat) (branches : Nat → DLDS.NaturalDeduction.Tree) :
    (caseTree i vs branches).conclusion=result :=
  applyCases_conclusion i vs _ branches

theorem applyCases_formed (i : Nat) (vs : List Nat) (major : DLDS.NaturalDeduction.Tree) (branches : Nat → DLDS.NaturalDeduction.Tree)
    (formed : major.wellFormedB=true) (goal : major.conclusion=choices i vs)
    (branchFormed : ∀ v ∈ vs, (branches v).wellFormedB=true)
    (branchGoal : ∀ v ∈ vs, (branches v).conclusion=position i v >> result) :
    (applyCases i vs major branches).wellFormedB=true := by
  induction vs generalizing major with
  | nil => simpa [applyCases,DLDS.NaturalDeduction.Tree.wellFormedB,DLDS.NaturalDeduction.Tree.conclusion,formed,goal,
      choices,casesFormula,chain,totality,result] 
  | cons v vs ih =>
      apply ih
      · simp [DLDS.NaturalDeduction.Tree.wellFormedB,formed,goal,branchFormed v (by simp),
          branchGoal v (by simp),choices,casesFormula,chain,position,result]
      · rfl
      · intro x hx; exact branchFormed x (by simp [hx])
      · intro x hx; exact branchGoal x (by simp [hx])

theorem caseTree_formed (i : Nat) (vs : List Nat) (branches : Nat → DLDS.NaturalDeduction.Tree)
    (formed : ∀ v ∈ vs, (branches v).wellFormedB=true)
    (goals : ∀ v ∈ vs, (branches v).conclusion=position i v >> result) :
    (caseTree i vs branches).wellFormedB=true :=
  applyCases_formed i vs _ branches rfl rfl formed goals

theorem applyCases_nodes (i : Nat) (vs : List Nat) (major : DLDS.NaturalDeduction.Tree) (branches : Nat → DLDS.NaturalDeduction.Tree) :
    (applyCases i vs major branches).nodeCount =
      major.nodeCount+2+(vs.map (fun v => (branches v).nodeCount+1)).sum := by
  induction vs generalizing major with
  | nil => simp [applyCases,DLDS.NaturalDeduction.Tree.nodeCount]
  | cons v vs ih => simp [applyCases,ih,DLDS.NaturalDeduction.Tree.nodeCount]; omega

theorem caseTree_nodes (i : Nat) (vs : List Nat) (branches : Nat → DLDS.NaturalDeduction.Tree) :
    (caseTree i vs branches).nodeCount =
      3+(vs.map (fun v => (branches v).nodeCount+1)).sum := by
  simpa [caseTree,DLDS.NaturalDeduction.Tree.nodeCount] using applyCases_nodes i vs (.hyp (choices i vs)) branches

theorem applyCases_dependencies (i : Nat) (vs : List Nat) (major : DLDS.NaturalDeduction.Tree) (branches : Nat → DLDS.NaturalDeduction.Tree)
    (f : Formula) (mem : f ∈ (applyCases i vs major branches).dependencies) :
    f ∈ major.dependencies ∨ f=totality i ∨ ∃ v ∈ vs, f ∈ (branches v).dependencies := by
  induction vs generalizing major with
  | nil => simpa [applyCases,DLDS.NaturalDeduction.Tree.dependencies] using mem
  | cons v vs ih =>
      rcases ih _ mem with h | h | ⟨w,hw,hf⟩
      · simp only [DLDS.NaturalDeduction.Tree.dependencies,List.mem_eraseDups,List.mem_append] at h
        rcases h with h | h
        · exact Or.inl h
        · exact Or.inr (Or.inr ⟨v,by simp,h⟩)
      · exact Or.inr (Or.inl h)
      · exact Or.inr (Or.inr ⟨w,by simp [hw],hf⟩)

theorem caseTree_dependencies (i : Nat) (vs : List Nat) (branches : Nat → DLDS.NaturalDeduction.Tree)
    (f : Formula) (mem : f ∈ (caseTree i vs branches).dependencies) :
    f=choices i vs ∨ f=totality i ∨ ∃ v ∈ vs, f ∈ (branches v).dependencies := by
  simpa only [DLDS.NaturalDeduction.Tree.dependencies,List.mem_singleton] using
    applyCases_dependencies i vs (.hyp (choices i vs)) branches f mem

end DLDS.NonHamiltonicity.GraphProof
