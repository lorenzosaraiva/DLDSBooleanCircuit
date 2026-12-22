import DLDS.ProofSearch.GridSearch.BinaryWords
import DLDS.ProofSearch.GridSearch.Row

 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic.BranchingGrid

structure BinaryFields (n K : Nat) where
  tag : Fin 3 → Bool
  source : Fin (indexBits K) → Bool
  minor : Fin (indexBits K) → Bool
  target : Fin (indexBits K) → Bool
  antecedent : Fin (indexBits n) → Bool
  conclusion : Fin (indexBits n) → Bool

def binaryInstructionFields {n K : Nat} : BranchInstruction n K → BinaryFields n K
  | .idle => ⟨wordBits 3 0, wordBits _ 0, wordBits _ 0, wordBits _ 0, wordBits _ 0, wordBits _ 0⟩
  | .stop a => ⟨wordBits 3 1, wordBits _ a.val, wordBits _ 0, wordBits _ 0, wordBits _ 0, wordBits _ 0⟩
  | .move a b => ⟨wordBits 3 2, wordBits _ a.val, wordBits _ 0, wordBits _ b.val, wordBits _ 0, wordBits _ 0⟩
  | .fork a b => ⟨wordBits 3 3, wordBits _ a.val, wordBits _ 0, wordBits _ b.val, wordBits _ 0, wordBits _ 0⟩
  | .intro a b c d => ⟨wordBits 3 4, wordBits _ a.val, wordBits _ 0, wordBits _ b.val, wordBits _ c.val, wordBits _ d.val⟩
  | .elim a b c d => ⟨wordBits 3 5, wordBits _ a.val, wordBits _ b.val, wordBits _ c.val, wordBits _ 0, wordBits _ d.val⟩

def binaryFieldsSelectors {n K : Nat} (f : BinaryFields n K) : Fields n K :=
  ⟨selectWord f.tag, selectWord f.source, selectWord f.minor, selectWord f.target,
    selectWord f.antecedent, selectWord f.conclusion⟩

@[simp] theorem tagSelector (i : Fin 6) :
    @selectWord 3 6 (wordBits 3 i.val) = oneHot (some i) :=
  selectWord_encoded (by decide) i

@[simp] theorem indexSelector {n : Nat} (i : Fin n) :
    @selectWord (indexBits n) n (wordBits (indexBits n) i.val) = oneHot (some i) :=
  selectWord_encoded (indexBits_cover n) i

theorem binaryFields_roundtrip {n K : Nat} (i : BranchInstruction n K) :
    decodeFields (binaryFieldsSelectors (binaryInstructionFields i)) = i := by
  have tags (i : Fin 6) : firstSet (@selectWord 3 6 (wordBits 3 i.val)) = some i := by simp
  cases i <;> simp only [binaryInstructionFields, binaryFieldsSelectors, decodeFields]
  all_goals simp only [show (0:Nat) = (0:Fin 6).val from rfl,
    show (1:Nat) = (1:Fin 6).val from rfl, show (2:Nat) = (2:Fin 6).val from rfl,
    show (3:Nat) = (3:Fin 6).val from rfl, show (4:Nat) = (4:Fin 6).val from rfl,
    show (5:Nat) = (5:Fin 6).val from rfl, tags, indexSelector, firstSet_oneHot,
    Option.map_some]

def binaryRowWidth (n K : Nat) : Nat :=
  3 + (indexBits K + (indexBits K + (indexBits K + (indexBits n + indexBits n))))
def binaryWidth (n h K : Nat) : Nat := h * binaryRowWidth n K

def packBinaryFields {n K : Nat} (f : BinaryFields n K) : Fin (binaryRowWidth n K) → Bool :=
  joinBits f.tag (joinBits f.source (joinBits f.minor
    (joinBits f.target (joinBits f.antecedent f.conclusion))))
/-- Splits a binary row into its tag, three carrier fields and two formula fields in register order. -/
def unpackBinaryFields {n K : Nat} (bits : Fin (binaryRowWidth n K) → Bool) : BinaryFields n K :=
  ⟨leftBits bits, leftBits (rightBits bits), leftBits (rightBits (rightBits bits)),
    leftBits (rightBits (rightBits (rightBits bits))),
    leftBits (rightBits (rightBits (rightBits (rightBits bits)))),
    rightBits (rightBits (rightBits (rightBits (rightBits bits))))⟩

@[simp] theorem unpackBinaryFields_pack {n K : Nat} (f : BinaryFields n K) :
    unpackBinaryFields (packBinaryFields f) = f := by
  cases f; simp [unpackBinaryFields, packBinaryFields]

abbrev BinaryRegister (n h K : Nat) := Fin (binaryWidth n h K) → Bool

def binaryEncode {n h K : Nat} (a : OccurrenceAssignment n h K) : BinaryRegister n h K :=
  fun bit =>
    let address : Fin h × Fin (binaryRowWidth n K) := finProdFinEquiv.symm bit
    packBinaryFields (binaryInstructionFields (a address.1)) address.2

def binaryDecode {n h K : Nat} (bits : BinaryRegister n h K) : OccurrenceAssignment n h K :=
  fun row => decodeFields (binaryFieldsSelectors
    (unpackBinaryFields (fun col => bits (finProdFinEquiv (row,col)))))

theorem binaryDecode_encode {n h K : Nat} (a : OccurrenceAssignment n h K) :
    binaryDecode (binaryEncode a) = a := by
  funext row
  simp only [binaryDecode,binaryEncode,Equiv.symm_apply_apply,unpackBinaryFields_pack]
  exact binaryFields_roundtrip (a row)


theorem binaryRowWidth_le (n K : Nat) : binaryRowWidth n K ≤ 3+3*K+2*n := by
  have := indexBits_le n
  have := indexBits_le K
  unfold binaryRowWidth
  omega
end DLDS.ProofSearch.GridSearch
