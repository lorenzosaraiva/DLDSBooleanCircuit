import DLDS.ProofSearch.GridSearch.BinarySelectors
import DLDS.ProofSearch.GridSearch.InputBinding
import DLDS.ProofSearch.GridSearch.PrefixCircuit


namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic DLDS.Flow.Semantic.BranchingGrid DLDS.Search.Circuit DLDS.Search.Circuit.Shared DLDS.Flow.GridCertificateSoundness

def binaryPrefixProgram (fs : List Formula) (goal : Formula) (h K : Nat) :
    Program (binaryWidth fs.length h K) :=
  bindProgram (decoderSequence fs.length h K) (decoderOutputs fs.length h K) (prefixProgram fs goal h K)

theorem binaryPrefixProgram_value (fs : List Formula) (goal : Formula) (h K : Nat) (bits : Bits) :
    (binaryPrefixProgram fs goal h K).value bits =
      prefixMarkedB fs goal h K (binaryDecode (fun i => bits i.val)) := by
  unfold binaryPrefixProgram
  rw [bindProgram_value _ _ _ (inputBits (expandBinary (fun i => bits i.val))) bits]
  · rw [prefixProgram_value]
    have same : (fun i : Fin (width fs.length h K) =>
        inputBits (expandBinary (fun b => bits b.val)) i.val) =
        expandBinary (fun b => bits b.val) := funext (inputBits_inside _)
    rw [same,decode_expandBinary]
  · intro i
    rw [decoder_value,inputBits_inside]

def binaryPrefixCircuit (fs : List Formula) (goal : Formula) (h K : Nat) : Circuit :=
  (binaryPrefixProgram fs goal h K).oracle

theorem binary_xor (fs : List Formula) (goal : Formula) (h K : Nat) (bits : Bits)
    (clean : ∀ wire, binaryWidth fs.length h K ≤ wire → wire < (binaryPrefixProgram fs goal h K).target → bits wire = false) :
    eval (binaryPrefixCircuit fs goal h K) bits = Function.update bits (binaryPrefixProgram fs goal h K).target
      (bits (binaryPrefixProgram fs goal h K).target ^^ prefixMarkedB fs goal h K (binaryDecode (fun i => bits i.val))) := by
  rw [binaryPrefixCircuit, Program.oracle_xor _ bits clean, binaryPrefixProgram_value]


def binaryInputBits {n h K : Nat} (register : BinaryRegister n h K) : Bits :=
  fun i => if hi : i < binaryWidth n h K then register ⟨i,hi⟩ else false

@[simp] theorem binaryInputBits_inside {n h K : Nat} (register : BinaryRegister n h K)
    (i : Fin (binaryWidth n h K)) : binaryInputBits register i.val = register i := by
  simp [binaryInputBits,i.isLt]

theorem binaryInputBits_clean {n h K : Nat} (register : BinaryRegister n h K) (i : Nat)
    (outside : binaryWidth n h K ≤ i) : binaryInputBits register i = false := by
  simp [binaryInputBits,Nat.not_lt.mpr outside]

def binaryRegisterState (fs : List Formula) (goal : Formula) (h K : Nat)
    (register : BinaryRegister fs.length h K) (target : Bool) : Bits :=
  Function.update (binaryInputBits register) (binaryPrefixProgram fs goal h K).target target

theorem binary_register_inside (fs : List Formula) (goal : Formula) (h K : Nat)
    (register : BinaryRegister fs.length h K) (target : Bool) (i : Fin (binaryWidth fs.length h K)) :
    binaryRegisterState fs goal h K register target i.val = register i := by
  have different : i.val ≠ (binaryPrefixProgram fs goal h K).target := by
    have := i.isLt; simp only [Program.target]; omega
  simp [binaryRegisterState, different]

/-- The binary prefix circuit XORs its target with the marking bit of the decoded register and restores the encoded input and work wires. -/
theorem _root_.DLDS.ProofSearch.oracle_xor (fs : List Formula) (goal : Formula) (h K : Nat)
    (register : BinaryRegister fs.length h K) (target : Bool) :
    eval (binaryPrefixCircuit fs goal h K) (binaryRegisterState fs goal h K register target) =
      binaryRegisterState fs goal h K register (target ^^ prefixMarkedB fs goal h K (binaryDecode register)) := by
  have clean (i : Nat) (lower : binaryWidth fs.length h K ≤ i)
      (upper : i < (binaryPrefixProgram fs goal h K).target) :
      binaryRegisterState fs goal h K register target i = false := by
    simp [binaryRegisterState, show i ≠ (binaryPrefixProgram fs goal h K).target by omega,
      binaryInputBits_clean register i lower]
  rw [binary_xor fs goal h K _ clean]
  have register_eq : (fun i : Fin (binaryWidth fs.length h K) => binaryRegisterState fs goal h K register target i.val) =
      register := funext (binary_register_inside fs goal h K register target)
  rw [register_eq]
  simp only [binaryRegisterState, Function.update_self, Function.update_idem]

theorem binary_input (fs : List Formula) (goal : Formula) (h K : Nat)
    (register : BinaryRegister fs.length h K) :
    eval (binaryPrefixCircuit fs goal h K) (binaryInputBits register) (binaryPrefixProgram fs goal h K).target =
      prefixMarkedB fs goal h K (binaryDecode register) := by
  rw [binary_xor fs goal h K _ (fun i lower _ => binaryInputBits_clean register i lower)]
  simp only [Function.update_self]
  rw [binaryInputBits_clean register _ (by simp [Program.target])]
  simp only [Bool.false_xor, binaryInputBits_inside]


end DLDS.ProofSearch.GridSearch
