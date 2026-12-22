import DLDS.NonHamiltonicity.CliqueProof.Family

 

section
namespace DLDS.NonHamiltonicity.GraphProof.CliqueIsolate
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Size.CrossCertificate

/-- The case subtree reached after a history of successful clique choices. -/
def splitAtHistory (n fuel : Nat) (history : List Nat) : DLDS.NaturalDeduction.Tree :=
  caseTree (history.length+1) (vertices n) fun v =>
    if v ∈ history then obstruction (history.idxOf v+1) v (history.length+1) v
    else if history.isEmpty || adjacent n (history.getLastD 0) v then branch n fuel history v
    else obstruction history.length (history.getLastD 0) (history.length+1) v

theorem split_root (n fuel : Nat) :
    splitAtHistory n fuel [] = caseTree 1 (vertices n) (branch n fuel []) := by
  simp [splitAtHistory]

theorem branch_step (n fuel : Nat) (xs : List Nat) (u : Nat) :
    branch n (fuel+1) xs u = .intro (position (xs.length+1) u) result
      (splitAtHistory n fuel (xs++[u])) := by
  simp [branch,splitAtHistory]

theorem major_layer (i : Nat) (vs : List Nat) (b : Nat → DLDS.NaturalDeduction.Tree) (a s : DLDS.NaturalDeduction.Tree) (e : Nat)
    (hm : s ∈ layer a e) : s ∈ layer (applyCases i vs a b) (vs.length+1+e) := by
  induction vs generalizing a e with
  | nil => simpa [applyCases,layer,Nat.add_comm] using Or.inl (b := s ∈ layer (.hyp (totality i)) e) hm
  | cons v vs ih =>
    apply (show vs.length+1+(e+1) = (v::vs).length+1+e by simp; omega) ▸
      ih (.elim (position i v >> result) (choices i vs) a (b v)) (e+1)
    exact List.mem_append_left _ hm

theorem branch_layer (i n v e : Nat) (b : Nat → DLDS.NaturalDeduction.Tree) (a s : DLDS.NaturalDeduction.Tree)
    (hv : v ∈ vertices n) (mem : s ∈ layer (b v) e) :
    s ∈ layer (applyCases i (vertices n) a b) (v+1+e) := by
  induction n generalizing a with
  | zero => simp [vertices] at hv
  | succ n ih =>
    rcases List.mem_cons.mp hv with eq | prior
    · subst v
      have hin : s ∈ layer (.elim (position i (n+1) >> result) (choices i (vertices n)) a (b (n+1))) (e+1) :=
        List.mem_append_right _ mem
      have ha := major_layer i (vertices n) b _ s _ hin
      simpa only [vertices_length,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using ha
    · exact ih _ prior

def descent (xs : List Nat) : Nat := (xs.map (·+2)).sum


theorem vertices_nodup (k : Nat) : (vertices k).Nodup := by
  rw [vertices_reverse,List.nodup_reverse]; exact List.nodup_range' ..


end DLDS.NonHamiltonicity.GraphProof.CliqueIsolate

end
section
namespace DLDS.NonHamiltonicity.GraphProof.CliqueIsolate
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Size.CrossCertificate

theorem major_dependencies {i : Nat} {vs : List Nat} {a : DLDS.NaturalDeduction.Tree} {b : Nat → DLDS.NaturalDeduction.Tree}
    {f : Formula} (mem : f ∈ a.dependencies) : f ∈ (applyCases i vs a b).dependencies := by
  induction vs generalizing a with
  | nil => simp [applyCases,DLDS.NaturalDeduction.Tree.dependencies,mem]
  | cons v vs ih => exact ih (by simp [DLDS.NaturalDeduction.Tree.dependencies,mem])

theorem branch_dependencies {i : Nat} {vs : List Nat} {a : DLDS.NaturalDeduction.Tree} {b : Nat → DLDS.NaturalDeduction.Tree}
    {v : Nat} {f : Formula} (hv : v ∈ vs) (mem : f ∈ (b v).dependencies) :
    f ∈ (applyCases i vs a b).dependencies := by
  induction vs generalizing a with
  | nil => simp at hv
  | cons w vs ih =>
    rcases List.mem_cons.mp hv with rfl | prior
    · apply major_dependencies (a:=.elim (position i v >> result) (choices i vs) a (b v))
      simp [DLDS.NaturalDeduction.Tree.dependencies,mem]
    · exact ih prior

def repeatFormula (i j v : Nat) := position i v >> (position j v >> result)


end DLDS.NonHamiltonicity.GraphProof.CliqueIsolate

end
