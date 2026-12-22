import DLDS.Search.ReadingOracle

 

namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Permitted
open DLDS.ProofSearch.GridSearch (wordValue wordBits wordValue_wordBits)
open DLDS.Search.SelectorRegister

private theorem bits_of_value {k} (x : Fin k → Bool) : wordBits k (wordValue x) = x := by
  funext i
  simp only [wordValue,wordBits]
  generalize hp : BitVec.ofBoolListLE (List.ofFn x) = v
  have hh := congrArg (fun a => a.getLsbD i.val) hp
  dsimp only at hh
  rw [BitVec.getLsbD_ofBoolListLE] at hh
  simpa [List.getD,i.isLt] using hh.symm

/-- Compare the little-endian field to an untruncated natural index. -/
def indexMatch {n k} (x : Fin k → Expr n) (i : Nat) : Expr n :=
  if i < 2^k then fieldEqual x (fun j => .constant (wordBits k i j)) else .constant false

theorem indexMatch_value {n k} (x : Fin k → Expr n) (i) (s : DLDS.Search.Circuit.Bits) :
    (indexMatch x i).value s = decide (wordValue (fun j => (x j).value s) = i) := by
  let bits := fun j => (x j).value s
  have bound : wordValue bits < 2^k := by simpa [wordValue] using (BitVec.ofBoolListLE (List.ofFn bits)).isLt
  by_cases hi : i < 2^k
  · simp only [indexMatch,hi,if_true,fieldEqual_value,Expr.value]
    apply Bool.eq_iff_iff.mpr; simp only [decide_eq_true_eq]
    constructor
    · intro e; simpa only [wordValue_wordBits _ _ hi] using congrArg wordValue e
    · intro e; rw [← e]; exact (bits_of_value bits).symm
  · have ne : wordValue bits ≠ i := by omega
    simp [indexMatch,hi,Expr.value,show wordValue (fun j => (x j).value s) ≠ i from ne]

/-- Boolean selection over the positions of a stored list. A missing index contributes false. -/
def indexSelect {n k} (xs : List α) (x : Fin k → Expr n) (f : Nat → α → Expr n) : Expr n :=
  Expr.any (List.ofFn fun i : Fin xs.length => (indexMatch x i).conj (f i xs[i]))

theorem indexSelect_value {n k} (xs : List α) (x : Fin k → Expr n) (f : Nat → α → Expr n) (s : DLDS.Search.Circuit.Bits) :
    (indexSelect xs x f).value s =
    let j := wordValue (fun i => (x i).value s)
    (xs[j]?).any (fun a => (f j a).value s) := by
  dsimp only
  let j := wordValue (fun i => (x i).value s)
  apply Bool.eq_iff_iff.mpr
  simp only [indexSelect,Expr.value_any,List.any_eq_true,List.mem_ofFn,Expr.value,
    Bool.and_eq_true,indexMatch_value,decide_eq_true_eq]
  by_cases hj : j < xs.length
  · rw [List.getElem?_eq_getElem hj]
    constructor
    · rintro ⟨_,⟨i,rfl⟩,hf⟩
      simp only [Expr.value,Bool.and_eq_true,indexMatch_value,decide_eq_true_eq] at hf
      change j = i.val ∧ _ at hf
      rcases hf with ⟨hi,hf⟩
      change (f j xs[j]).value s = true
      simpa only [hi] using hf
    · intro h
      refine ⟨_,⟨⟨j,hj⟩,rfl⟩,?_⟩
      simp only [Expr.value,Bool.and_eq_true,indexMatch_value,decide_eq_true_eq]
      exact ⟨rfl,h⟩
  · rw [List.getElem?_eq_none (by omega : xs.length ≤ j)]
    constructor
    · rintro ⟨_,⟨i,rfl⟩,hi⟩
      simp only [Expr.value,Bool.and_eq_true,indexMatch_value,decide_eq_true_eq] at hi
      have hh : j = i.val := hi.1
      exact (hj (hh.symm ▸ i.isLt)).elim
    · simp
end DLDS.Search.ReadingOracle
