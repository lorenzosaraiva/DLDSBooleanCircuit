import DLDS.Flow.Certificate.OccurrenceCoverage.HypothesisContexts
import DLDS.NonHamiltonicity.CliqueProof.Height


open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Flow.OccurrenceCoverage DLDS.Size.CrossCertificate DLDS.NonHamiltonicity.GraphProof DLDS.NonHamiltonicity.GraphProof.CliqueIsolate
namespace DLDS.Flow.FullCoverage

theorem closing_leaves (t : DLDS.NaturalDeduction.Tree) (ctx : List Formula) :
    hypothesisFormulas (DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding.closeOver ctx t)=hypothesisFormulas t := by
  induction ctx with
  | nil => rfl
  | cons a rest ih => exact ih

theorem major_leaves (i : Nat) (vs : List Nat) (a : DLDS.NaturalDeduction.Tree) (b : Nat → DLDS.NaturalDeduction.Tree) :
    hypothesisFormulas a ⊆ hypothesisFormulas (applyCases i vs a b) := by
  induction vs generalizing a with
  | nil => exact Finset.subset_union_left
  | cons v vs ih => exact Finset.subset_union_left.trans (ih (.elim (position i v >> result) (choices i vs) a (b v)))

theorem choice_leaves (i : Nat) (vs : List Nat) (a : DLDS.NaturalDeduction.Tree) (b : Nat → DLDS.NaturalDeduction.Tree) (v : Nat)
    (hv : v∈vs) : hypothesisFormulas (b v) ⊆ hypothesisFormulas (applyCases i vs a b) := by
  induction vs generalizing a with
  | nil => contradiction
  | cons w ws ih =>
    rcases List.mem_cons.mp hv with rfl | prior
    · exact Finset.subset_union_right.trans (major_leaves i ws (.elim (position i v >> result) (choices i ws) a (b v)) b)
    · exact ih _ prior

theorem history_leaves (n fuel : Nat) (pre more : List Nat)
    (distinct : (pre++more).Nodup) (range : ∀ v∈pre++more,1≤v ∧ v<n) :
    hypothesisFormulas (splitAtHistory n fuel (pre++more)) ⊆
    hypothesisFormulas (splitAtHistory n (fuel+more.length) pre) := by
  induction more generalizing pre with
  | nil => simp
  | cons v tail ih =>
    have bound := range v (by simp)
    have absent : v∉pre := fun m => (List.nodup_append.mp distinct).2.2 v m v (by simp) rfl
    have allowed : (pre.isEmpty || adjacent n (pre.getLastD 0) v)=true := by
      cases pre with
      | nil => rfl
      | cons x xs =>
        have mem : (x::xs).getLastD 0∈x::xs := by
          change ((x::xs).getLast?).getD 0 ∈ _
          rw [List.getLast?_eq_some_getLast (by simp)]
          exact List.getLast_mem _
        have b := range _ (List.mem_append_left _ mem)
        simp only [List.isEmpty_cons,Bool.false_or,adjacent,decide_eq_true_eq]
        exact ⟨b.2,bound.2,fun eq => absent (eq ▸ mem)⟩
    have sub := ih (pre++[v]) (by simpa using distinct) (by simpa using range)
    rw [List.append_assoc,List.singleton_append] at sub
    apply sub.trans
    let dispatch := fun y => if y∈pre then obstruction (pre.idxOf y+1) y (pre.length+1) y
      else if pre.isEmpty || adjacent n (pre.getLastD 0) y then branch n (fuel+tail.length+1) pre y
      else obstruction pre.length (pre.getLastD 0) (pre.length+1) y
    have h := choice_leaves (pre.length+1) (vertices n) (.hyp (choices (pre.length+1) (vertices n))) dispatch v
      ((vertices_member n v).mpr ⟨bound.1,by omega⟩)
    have eq : dispatch v = .intro (position (pre.length+1) v) result
        (splitAtHistory n (fuel+tail.length) (pre++[v])) := by
      simp only [dispatch,if_neg absent,allowed,if_true,branch_step]
    rw [eq] at h
    exact h

theorem intermediate_repeat_leaf (k : Nat) (i j v : Nat) (le : i<j) (endAt : j≤k)
    (vertex : v∈vertices k) : repeatFormula (i+1) (j+1) v ∈ hypothesisFormulas (tree k) := by
  obtain ⟨xs,perm,idx⟩ := prescribed_index (show i<k by omega) vertex
  have len := perm.length_eq.trans (vertices_length k)
  let hist := xs.take j
  have hlen : hist.length=j := by simp [hist,len,Nat.min_eq_left endAt]
  have mem : v∈hist := (List.mem_take_iff_idxOf_lt (perm.mem_iff.mpr vertex)).mpr (by omega)
  have pos : hist.idxOf v=i := by
    have h := List.idxOf_append_of_mem (l₂:=xs.drop j) mem
    simpa [hist,List.take_append_drop,idx] using h.symm
  have sub := history_leaves (k+1) (k-j) [] hist (by simpa [hist] using (perm.nodup_iff.mpr (vertices_nodup k)).take (i:=j))
    (by
      intro x hx
      have m := (vertices_member k x).mp (perm.mem_iff.mp (List.mem_of_mem_take (by simpa [hist] using hx)))
      omega)
  have fuel : k-j+hist.length=k := by omega
  simp only [List.nil_append,fuel,split_root] at sub
  change _ ∈ hypothesisFormulas (DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding.closeOver _ _)
  rw [closing_leaves]
  apply sub
  apply dependencies_in_leaves
  apply List.mem_toFinset.mpr
  unfold splitAtHistory caseTree
  apply branch_dependencies (v:=v) ((vertices_member _ v).mpr (by have := (vertices_member k v).mp vertex; omega))
  simp [mem,hlen,pos,obstruction,DLDS.NaturalDeduction.Tree.dependencies,repeatFormula]

theorem clique_repeat_count (k : Nat) :
    k * (∑ j : Fin k, (j.val+1)) ≤ (hypothesisFormulas (tree k)).card := by
  let code := fun (q : (Fin k) × (Σ j : Fin k, Fin (j.val+1))) =>
    repeatFormula (q.2.2.val+1) (q.2.1.val+2) (q.1.val+1)
  have inj : Function.Injective code := by
    rintro ⟨v,j,i⟩ ⟨w,b,a⟩ same
    simp only [code,repeatFormula,Formula.implication.injEq,position_eq_position] at same
    obtain rfl : v=w := Fin.ext (by omega)
    obtain rfl : j=b := Fin.ext (by omega)
    obtain rfl : i=a := Fin.ext (by omega)
    rfl
  have h := Finset.card_le_card_of_injOn (s:=Finset.univ) (t:=hypothesisFormulas (tree k)) code
    (fun q _ => intermediate_repeat_leaf k q.2.2.val (q.2.1.val+1) (q.1.val+1) q.2.2.isLt
      (by have := q.2.1.isLt; omega) ((vertices_member _ _).mpr ⟨by omega,by have := q.1.isLt; omega⟩)) inj.injOn
  simpa [Fintype.card_prod,Fintype.card_sigma] using h

theorem triangular_card (k : Nat) :
    2*(∑ j : Fin k, (j.val+1))=k*(k+1) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc,Fin.val_last,Nat.mul_add,ih]
    ring


end DLDS.Flow.FullCoverage
