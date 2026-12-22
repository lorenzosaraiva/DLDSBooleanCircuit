import DLDS.NonHamiltonicity.GraphProof.PathDerivation

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
open PathGraph (closing closing_formed closing_conclusion)

/-- Branches on the next vertex, using an obstruction for repetition or a failed edge test. It recurses along an admissible edge and closes the branch at zero fuel. -/
def branch (edge : Nat → Nat → Bool) (n : Nat) : Nat → List Nat → Nat → DLDS.NaturalDeduction.Tree
 | 0, preceding, current => closing n (preceding.headD current) current
 | fuel+1, preceding, current =>
   let visited := preceding ++ [current]
   let i := preceding.length+1
   .intro (position i current) result
     (caseTree (i+1) (vertices n) fun v =>
       if v ∈ visited then obstruction (visited.idxOf v+1) v (i+1) v
       else if edge current v then branch edge n fuel visited v
       else obstruction i current (i+1) v)

def body (edge : Nat → Nat → Bool) (n : Nat) : DLDS.NaturalDeduction.Tree := caseTree 1 (vertices n) (branch edge n (n-1) [])
def tree (edge : Nat → Nat → Bool) (n : Nat) : DLDS.NaturalDeduction.Tree := closeDependencies (body edge n)


variable (edge : Nat → Nat → Bool)

theorem branch_conclusion (n fuel : Nat) (preceding : List Nat) (current : Nat)
    (dimension : preceding.length+fuel+1=n) :
    (branch edge n fuel preceding current).conclusion=position (preceding.length+1) current >> result := by
 cases fuel with
 | zero => simp only [Nat.add_zero] at dimension
           simp only [branch,closing_conclusion,dimension]
 | succ fuel => rfl

theorem branch_formed (n fuel : Nat) (preceding : List Nat) (current : Nat)
    (dimension : preceding.length+fuel+1=n) :
    (branch edge n fuel preceding current).wellFormedB=true := by
 induction fuel generalizing preceding current with
 | zero => exact _root_.DLDS.NonHamiltonicity.GraphProof.PathGraph.closing_formed ..
 | succ fuel ih =>
   have allFormed : ∀ v ∈ vertices n,
     (if v ∈ preceding ++ [current] then obstruction ((preceding ++ [current]).idxOf v+1) v (preceding.length+2) v
      else if edge current v then branch edge n fuel (preceding++[current]) v
      else obstruction (preceding.length+1) current (preceding.length+2) v).wellFormedB=true := by
     intro v hv
     split_ifs
     · exact obstruction_formed ..
     · exact ih _ _ (by simp; omega)
     · exact obstruction_formed ..
   have allGoals : ∀ v ∈ vertices n,
     (if v ∈ preceding ++ [current] then obstruction ((preceding ++ [current]).idxOf v+1) v (preceding.length+2) v
      else if edge current v then branch edge n fuel (preceding++[current]) v
      else obstruction (preceding.length+1) current (preceding.length+2) v).conclusion=
       position (preceding.length+2) v >> result := by
     intro v hv
     split_ifs
     · rfl
     · simpa using branch_conclusion edge n fuel (preceding++[current]) v (by simp; omega)
     · rfl
   have formed := caseTree_formed (preceding.length+2) (vertices n) _ allFormed allGoals
   simpa only [branch,DLDS.NaturalDeduction.Tree.wellFormedB,caseTree_conclusion,beq_self_eq_true,Bool.and_true] using formed

theorem body_formed (n : Nat) (positive : 1 ≤ n) : (body edge n).wellFormedB=true :=
 caseTree_formed _ _ _ (fun v _ => branch_formed edge n (n-1) [] v (by simp; omega))
   (fun v _ => branch_conclusion edge n (n-1) [] v (by simp; omega))

theorem tree_formed (n : Nat) (positive : 1 ≤ n) : (tree edge n).wellFormedB=true :=
 closeDependencies_wellFormed _ (body_formed edge n positive)

theorem tree_closed (n : Nat) : (tree edge n).dependencies=[] := closeDependencies_closed _
end DLDS.NonHamiltonicity
