import DLDS.NonHamiltonicity.GraphProof.PathDerivation

 

namespace DLDS.NonHamiltonicity.GraphProof.CliqueIsolate
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

def adjacent (n u v : Nat) : Bool := decide (u < n ∧ v < n ∧ u ≠ v)
open PathGraph (closing closing_conclusion closing_formed)

/-- Builds a case tree over the next vertex of the clique-plus-isolate graph. It uses an obstruction for a repeated vertex or a missing edge, recurses on an admissible edge and closes the branch when the fuel reaches zero. -/
def branch (n : Nat) : Nat → List Nat → Nat → DLDS.NaturalDeduction.Tree
 | 0, preceding, current => closing n (preceding.headD current) current
 | fuel+1, preceding, current =>
   let visited := preceding ++ [current]
   let i := preceding.length+1
   .intro (position i current) result
     (caseTree (i+1) (vertices n) fun v =>
       if v ∈ visited then obstruction (visited.idxOf v+1) v (i+1) v
       else if adjacent n current v then branch n fuel visited v
       else obstruction i current (i+1) v)

def body (n : Nat) : DLDS.NaturalDeduction.Tree := caseTree 1 (vertices n) (branch n (n-1) [])
def tree (k : Nat) : DLDS.NaturalDeduction.Tree := closeDependencies (body (k+1))

theorem branch_conclusion (n fuel : Nat) (preceding : List Nat) (current : Nat)
    (dimension : preceding.length+fuel+1=n) :
    (branch n fuel preceding current).conclusion=position (preceding.length+1) current >> result := by
 cases fuel with
 | zero =>
   have dim : preceding.length+1=n := by omega
   simp only [branch,closing_conclusion,dim]
 | succ fuel => rfl

theorem branch_formed (n fuel : Nat) (preceding : List Nat) (current : Nat)
    (dimension : preceding.length+fuel+1=n) :
    (branch n fuel preceding current).wellFormedB=true := by
 induction fuel generalizing preceding current with
 | zero => exact closing_formed ..
 | succ fuel ih =>
   have allFormed : ∀ v ∈ vertices n,
     (if v ∈ preceding ++ [current] then obstruction ((preceding ++ [current]).idxOf v+1) v (preceding.length+2) v
      else if adjacent n current v then branch n fuel (preceding++[current]) v
      else obstruction (preceding.length+1) current (preceding.length+2) v).wellFormedB=true := by
     intro v hv
     split_ifs
     · exact obstruction_formed ..
     · exact ih _ _ (by simp; omega)
     · exact obstruction_formed ..
   have allGoals : ∀ v ∈ vertices n,
     (if v ∈ preceding ++ [current] then obstruction ((preceding ++ [current]).idxOf v+1) v (preceding.length+2) v
      else if adjacent n current v then branch n fuel (preceding++[current]) v
      else obstruction (preceding.length+1) current (preceding.length+2) v).conclusion=
       position (preceding.length+2) v >> result := by
     intro v hv
     split_ifs
     · rfl
     · simpa using branch_conclusion n fuel (preceding++[current]) v (by simp; omega)
     · rfl
   have formed := caseTree_formed (preceding.length+2) (vertices n) _ allFormed allGoals
   simpa only [branch,DLDS.NaturalDeduction.Tree.wellFormedB,caseTree_conclusion,beq_self_eq_true,Bool.and_true] using formed

theorem body_formed (n : Nat) (positive : 1 ≤ n) : (body n).wellFormedB=true :=
 caseTree_formed _ _ _ (fun v _ => branch_formed n (n-1) [] v (by simp; omega))
   (fun v _ => branch_conclusion n (n-1) [] v (by simp; omega))

theorem tree_formed (k : Nat) : (tree k).wellFormedB=true :=
 closeDependencies_wellFormed _ (body_formed _ (by omega))

theorem tree_closed (k : Nat) : (tree k).dependencies=[] := closeDependencies_closed _
end DLDS.NonHamiltonicity.GraphProof.CliqueIsolate
