import DLDS.NonHamiltonicity.CliqueProof.PermutationLayers
import DLDS.NonHamiltonicity.PositionalProof.PositionalTree

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Size.CrossCertificate
open CliqueIsolate (descent branch_layer)
variable (edge : Nat → Nat → Bool)
def splitAtHistory (n fuel : Nat) (history : List Nat) : DLDS.NaturalDeduction.Tree :=
  caseTree (history.length+1) (vertices n) fun v =>
    if v ∈ history then obstruction (history.idxOf v+1) v (history.length+1) v
    else if history.isEmpty || edge (history.getLastD 0) v then branch edge n fuel history v
    else obstruction history.length (history.getLastD 0) (history.length+1) v

theorem split_root (n fuel : Nat) :
    splitAtHistory edge n fuel [] = caseTree 1 (vertices n) (branch edge n fuel []) := by
  simp [splitAtHistory]

theorem branch_step (n fuel : Nat) (xs : List Nat) (u : Nat) :
    branch edge n (fuel+1) xs u = .intro (position (xs.length+1) u) result
      (splitAtHistory edge n fuel (xs++[u])) := by
  simp [branch,splitAtHistory]

theorem history_layer (n spare : Nat) (prefixList suffixList : List Nat)
    (unique : (prefixList++suffixList).Nodup)
    (bounds : ∀ v ∈ prefixList++suffixList, 1≤v ∧ v≤n)
    (walk : (prefixList++suffixList).IsChain (fun u v => edge u v=true)) :
    splitAtHistory edge n spare (prefixList++suffixList) ∈
      layer (splitAtHistory edge n (spare+suffixList.length) prefixList) (descent suffixList) := by
  induction suffixList generalizing prefixList with
  | nil => simp [descent,layer]
  | cons v tail ih =>
    have hv := bounds v (by simp)
    have absent : v ∉ prefixList := by
      intro m
      exact (List.nodup_append.mp unique).2.2 v m v (by simp) rfl
    have allowed : (prefixList.isEmpty || edge (prefixList.getLastD 0) v) = true := by
      cases prefixList with
      | nil => rfl
      | cons a xs =>
        have b := (List.isChain_append.mp walk).2.2
        have hl : (a::xs).getLastD 0 ∈ (a::xs).getLast? := by
          rw [List.getLastD_eq_getLast?, List.getLast?_eq_some_getLast (by simp)]
          rfl
        exact b _ hl v (by simp)
    have sub := ih (prefixList++[v]) (by simpa using unique) (by simpa using bounds) (by simpa using walk)
    let b := fun x => if x ∈ prefixList then obstruction (prefixList.idxOf x+1) x (prefixList.length+1) x
      else if prefixList.isEmpty || edge (prefixList.getLastD 0) x then branch edge n (spare+tail.length+1) prefixList x
      else obstruction prefixList.length (prefixList.getLastD 0) (prefixList.length+1) x
    have step : splitAtHistory edge n spare (prefixList++v::tail) ∈ layer (b v) (descent tail+1) := by
      simp only [b,if_neg absent,allowed,if_true,branch_step,layer]
      simpa only [List.append_assoc,List.singleton_append] using sub
    have all := branch_layer (prefixList.length+1) n v (descent tail+1) b (.hyp (choices (prefixList.length+1) (vertices n))) _
      ((vertices_member n v).mpr ⟨hv.1,by omega⟩) step
    change _ ∈ layer (applyCases _ _ _ b) _
    convert all using 2 <;> simp [descent] <;> omega


theorem order_layer (n : Nat) (xs : List Nat) (unique : xs.Nodup)
    (bounds : ∀ v∈xs, 1 ≤ v ∧ v ≤ n) (small : xs.length < n)
    (walk : xs.IsChain (fun u v => edge u v=true)) :
    splitAtHistory edge n (n-1-xs.length) xs ∈ layer (body edge n) (descent xs) := by
  have found := history_layer edge n (n-1-xs.length) [] xs (by simpa using unique)
    (by simpa using bounds) (by simpa using walk)
  simpa [show n-1-xs.length+xs.length=n-1 by omega,split_root,body] using found
end DLDS.NonHamiltonicity
