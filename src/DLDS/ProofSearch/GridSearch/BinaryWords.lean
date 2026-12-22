import Mathlib.Data.Nat.Log
import Mathlib.Tactic.Positivity
import DLDS.ProofSearch.GridSearch.Encoding

 

namespace DLDS.ProofSearch.GridSearch

def indexBits (n : Nat) : Nat := Nat.clog 2 n

def wordBits (w value : Nat) : Fin w → Bool :=
  fun i => (BitVec.ofNat w value).getLsbD i.val

def wordValue {w : Nat} (bits : Fin w → Bool) : Nat :=
  (BitVec.ofBoolListLE (List.ofFn bits)).toNat

theorem wordValue_wordBits (w value : Nat) (bound : value < 2^w) :
    wordValue (wordBits w value) = value := by
  have eq : BitVec.ofBoolListLE (List.ofFn (wordBits w value)) =
      BitVec.ofNat (List.ofFn (wordBits w value)).length value := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [List.length_ofFn] at hi ⊢
    rw [BitVec.getLsbD_ofBoolListLE]
    simp [List.getD, hi, wordBits, List.length_ofFn]
    simp only [BitVec.getElem_eq_testBit_toNat, BitVec.toNat_ofNat, List.length_ofFn]
  unfold wordValue
  rw [eq]
  simp [Nat.mod_eq_of_lt bound]

theorem wordBits_injective (w : Nat) (a b : Nat)
    (ha : a < 2^w) (hb : b < 2^w) :
    wordBits w a = wordBits w b ↔ a = b := by
  constructor
  · intro same
    have := congrArg wordValue same
    simpa [wordValue_wordBits w a ha,wordValue_wordBits w b hb] using this
  · rintro rfl; rfl

def selectWord {w n : Nat} (bits : Fin w → Bool) : Fin n → Bool :=
  fun i => decide (bits = wordBits w i.val)

theorem selectWord_encoded {w n : Nat} (cover : n ≤ 2^w) (index : Fin n) :
    selectWord (wordBits w index.val) = oneHot (some index) := by
  funext i
  simp only [selectWord,oneHot,Option.some.injEq]
  have eq := wordBits_injective w index.val i.val (index.isLt.trans_le cover) (i.isLt.trans_le cover)
  simp only [eq, Fin.ext_iff]

theorem indexBits_cover (n : Nat) : n ≤ 2^(indexBits n) :=
  Nat.le_pow_clog (by decide) n


theorem indexBits_le (n : Nat) : indexBits n ≤ n := by
  apply Nat.clog_le_of_le_pow
  induction n with
  | zero => simp
  | succ n ih =>
    rw [pow_succ]
    have pos : 0 < 2^n := by positivity
    omega
end DLDS.ProofSearch.GridSearch
