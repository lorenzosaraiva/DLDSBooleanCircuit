import DLDS.NonHamiltonicity.GraphProof.EmptyProof

 

namespace DLDS.NonHamiltonicity.GraphProof.PathGraph
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

def adjacent (u v : Nat) : Bool := u+1 == v || v+1 == u

def closing (n first last : Nat) : DLDS.NaturalDeduction.Tree :=
 .intro (position n last) result
  (.elim (position (n+1) first) result
    (obstruction n last (n+1) first)
    (.elim (position 1 first) (position (n+1) first)
      (.hyp (position 1 first >> position (n+1) first))
      (.hyp (position 1 first))))

def branch (n : Nat) : Nat → List Nat → Nat → DLDS.NaturalDeduction.Tree
 | 0, preceding, current => closing n (preceding.headD current) current
 | fuel+1, preceding, current =>
   let visited := preceding ++ [current]
   let i := preceding.length+1
   .intro (position i current) result
     (caseTree (i+1) (vertices n) fun v =>
       if v ∈ visited then obstruction (visited.idxOf v+1) v (i+1) v
       else if adjacent current v then branch n fuel visited v
       else obstruction i current (i+1) v)

def body (n : Nat) : DLDS.NaturalDeduction.Tree := caseTree 1 (vertices n) (branch n (n-1) [])
def tree (n : Nat) : DLDS.NaturalDeduction.Tree := closeDependencies (body n)

theorem closing_conclusion (n first last : Nat) :
    (closing n first last).conclusion=position n last >> result := rfl

theorem closing_formed (n first last : Nat) : (closing n first last).wellFormedB=true := by
 simp [closing,obstruction,DLDS.NaturalDeduction.Tree.wellFormedB,DLDS.NaturalDeduction.Tree.conclusion]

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
      else if adjacent current v then branch n fuel (preceding++[current]) v
      else obstruction (preceding.length+1) current (preceding.length+2) v).wellFormedB=true := by
     intro v hv
     split_ifs
     · exact obstruction_formed ..
     · exact ih _ _ (by simp; omega)
     · exact obstruction_formed ..
   have allGoals : ∀ v ∈ vertices n,
     (if v ∈ preceding ++ [current] then obstruction ((preceding ++ [current]).idxOf v+1) v (preceding.length+2) v
      else if adjacent current v then branch n fuel (preceding++[current]) v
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


end DLDS.NonHamiltonicity.GraphProof.PathGraph
