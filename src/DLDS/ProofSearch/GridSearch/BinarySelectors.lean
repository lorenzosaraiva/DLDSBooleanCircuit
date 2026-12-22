import DLDS.ProofSearch.GridSearch.BinaryEncoding
import DLDS.Search.Circuit.Shared.Registers

 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared

theorem equalConstant_select {scope w n : Nat} (wires : Fin w → Fin scope)
    (state : Bits) (i : Fin n) :
    (equalConstant wires (wordBits w i.val)).value state =
      selectWord (fun b => state (wires b).val) i := by
  rw [equalConstant_value]
  apply Bool.eq_iff_iff.mpr
  simp [selectWord, funext_iff]

def leftInputs {a b scope : Nat} (wires : Fin (a+b) → Fin scope) : Fin a → Fin scope :=
  fun i => wires (Fin.castAdd b i)
def rightInputs {a b scope : Nat} (wires : Fin (a+b) → Fin scope) : Fin b → Fin scope :=
  fun i => wires (Fin.natAdd a i)

/-- Builds the one-hot selector expressions by comparing each binary tag, carrier or formula field with the encoding of the requested index. -/
def rowSelectors {scope n K : Nat} (wires : Fin (binaryRowWidth n K) → Fin scope) :
    Fin (rowWidth n K) → Expr scope :=
  Fin.addCases (fun i => equalConstant (leftInputs wires) (wordBits 3 i.val))
    (Fin.addCases (fun i => equalConstant (leftInputs (rightInputs wires)) (wordBits (indexBits K) i.val))
      (Fin.addCases (fun i => equalConstant (leftInputs (rightInputs (rightInputs wires))) (wordBits (indexBits K) i.val))
        (Fin.addCases (fun i => equalConstant (leftInputs (rightInputs (rightInputs (rightInputs wires)))) (wordBits (indexBits K) i.val))
          (Fin.addCases (fun i => equalConstant (leftInputs (rightInputs (rightInputs (rightInputs (rightInputs wires))))) (wordBits (indexBits n) i.val))
            (fun i => equalConstant (rightInputs (rightInputs (rightInputs (rightInputs (rightInputs wires))))) (wordBits (indexBits n) i.val))))))

theorem rowSelectors_value {scope n K : Nat} (wires : Fin (binaryRowWidth n K) → Fin scope)
    (state : Bits) (i : Fin (rowWidth n K)) :
    (rowSelectors wires i).value state =
      packFields (binaryFieldsSelectors (unpackBinaryFields (fun b => state (wires b).val))) i := by
  refine Fin.addCases (fun a => ?_) (fun a => ?_) i
  · simp only [Fin.addCases_left,Fin.addCases_right,rowSelectors,packFields,joinBits,unpackBinaryFields,binaryFieldsSelectors,
      equalConstant_select,leftInputs,leftBits]
    rfl
  · refine Fin.addCases (fun b => ?_) (fun b => ?_) a
    · simp only [Fin.addCases_left,Fin.addCases_right,rowSelectors,packFields,joinBits,unpackBinaryFields,binaryFieldsSelectors,
        equalConstant_select,leftInputs,rightInputs,leftBits,rightBits] <;> rfl
    · refine Fin.addCases (fun c => ?_) (fun c => ?_) b
      · simp only [Fin.addCases_left,Fin.addCases_right,rowSelectors,packFields,joinBits,unpackBinaryFields,binaryFieldsSelectors,
          equalConstant_select,leftInputs,rightInputs,leftBits,rightBits] <;> rfl
      · refine Fin.addCases (fun d => ?_) (fun d => ?_) c
        · simp only [Fin.addCases_left,Fin.addCases_right,rowSelectors,packFields,joinBits,unpackBinaryFields,binaryFieldsSelectors,
            equalConstant_select,leftInputs,rightInputs,leftBits,rightBits] <;> rfl
        · refine Fin.addCases (fun e => ?_) (fun e => ?_) d <;>
            simp only [Fin.addCases_left,Fin.addCases_right,rowSelectors,packFields,joinBits,unpackBinaryFields,binaryFieldsSelectors,
              equalConstant_select,leftInputs,rightInputs,leftBits,rightBits] <;> rfl

def binarySelectors (n h K : Nat) : Fin (width n h K) → Expr (binaryWidth n h K) :=
  fun bit =>
    let address : Fin h × Fin (rowWidth n K) := finProdFinEquiv.symm bit
    rowSelectors (fun col => finProdFinEquiv (address.1,col)) address.2

def expandBinary {n h K : Nat} (bits : BinaryRegister n h K) : Register n h K :=
  fun bit =>
    let address : Fin h × Fin (rowWidth n K) := finProdFinEquiv.symm bit
    packFields (binaryFieldsSelectors (unpackBinaryFields
      (fun col => bits (finProdFinEquiv (address.1,col))))) address.2

theorem binarySelectors_value (n h K : Nat) (state : Bits) (i : Fin (width n h K)) :
    (binarySelectors n h K i).value state =
      expandBinary (fun b => state b.val) i := by
  exact rowSelectors_value _ state _

theorem decode_expandBinary {n h K : Nat} (bits : BinaryRegister n h K) :
    decode (expandBinary bits) = binaryDecode bits := by
  funext row
  simp [decode,expandBinary,binaryDecode]

def decoderStore (n h K : Nat) : (Fin (width n h K) → Nat) × Store :=
  vector (binaryWidth n h K) (width n h K) (binarySelectors n h K) #[]

def decoderSequence (n h K : Nat) : Sequence (binaryWidth n h K) :=
  assemble (binaryWidth n h K) (decoderStore n h K).2.toList

/-- Returns the output wire of the binary decoder store for each selector of the decoded register. -/
def decoderOutputs (n h K : Nat) :
    Fin (width n h K) → Fin (binaryWidth n h K+(decoderSequence n h K).length) :=
  fun i => ⟨(decoderStore n h K).1 i,by
    simpa only [decoderSequence,assemble_length,Array.length_toList] using
      (vector_correct (binaryWidth n h K) (width n h K) (binarySelectors n h K)
        #[] (by simp) (fun _ => false)).2.1 i⟩

theorem decoder_value (n h K : Nat) (state : Bits) (i : Fin (width n h K)) :
    (decoderSequence n h K).run state (decoderOutputs n h K i).val =
      expandBinary (fun b => state b.val) i := by
  have correct := (vector_correct (binaryWidth n h K) (width n h K) (binarySelectors n h K)
    #[] (by simp) state).2.2 i
  simpa only [decoderSequence,decoderOutputs,decoderStore,memory,run,Array.toList_empty,
    assemble,Sequence.run,binarySelectors_value] using correct
end DLDS.ProofSearch.GridSearch
