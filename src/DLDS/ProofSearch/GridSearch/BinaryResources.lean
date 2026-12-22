import DLDS.ProofSearch.GridSearch.BinaryCircuit
import DLDS.ProofSearch.GridSearch.PrefixResources

 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared

theorem equalConstant_size {scope w : Nat} (wires : Fin w → Fin scope) (bits : Fin w → Bool) :
    (equalConstant wires bits).size ≤ 1+3*w := by
  have bound := size_all ((List.finRange w).map fun i =>
    if bits i then Expr.bit (wires i) else Expr.neg (Expr.bit (wires i))) 2 (by
      intro e he
      obtain ⟨i,_,rfl⟩ := List.mem_map.mp he
      split <;> simp [Expr.size])
  simpa [equalConstant,Nat.mul_comm] using bound

theorem rowSelectors_size {scope n K : Nat} (wires : Fin (binaryRowWidth n K) → Fin scope)
    (i : Fin (rowWidth n K)) :
    (rowSelectors wires i).size ≤ 10+3*K+3*n := by
  have bound {w : Nat} (f : Fin w → Fin scope) (bits : Fin w → Bool)
      (small : w ≤ 3+K+n) : (equalConstant f bits).size ≤ 10+3*K+3*n := by
    have := equalConstant_size f bits
    omega
  have kn := indexBits_le K
  have nn := indexBits_le n
  refine Fin.addCases (fun a => ?_) (fun a => ?_) i
  · simp only [rowSelectors,Fin.addCases_left]; apply bound; omega
  · refine Fin.addCases (fun b => ?_) (fun b => ?_) a
    · simp only [rowSelectors,Fin.addCases_left,Fin.addCases_right]; apply bound; omega
    · refine Fin.addCases (fun c => ?_) (fun c => ?_) b
      · simp only [rowSelectors,Fin.addCases_left,Fin.addCases_right]; apply bound; omega
      · refine Fin.addCases (fun d => ?_) (fun d => ?_) c
        · simp only [rowSelectors,Fin.addCases_left,Fin.addCases_right]; apply bound; omega
        · refine Fin.addCases (fun e => ?_) (fun e => ?_) d <;>
            simp only [rowSelectors,Fin.addCases_left,Fin.addCases_right] <;> apply bound <;> omega

def decoderCodeBound (n h K : Nat) : Nat := h*(6+3*K+2*n)*(10+3*K+3*n)

theorem decoder_steps (n h K : Nat) :
    (decoderSequence n h K).length ≤ decoderCodeBound n h K := by
  have bound := vector_steps (binaryWidth n h K) (width n h K) (binarySelectors n h K)
    #[] (10+3*K+3*n) (fun i => rowSelectors_size _ _)
  simpa [decoderSequence,decoderStore,decoderCodeBound,width_closed] using bound

def binaryResourcePolynomial (n h K : Nat) : Nat :=
  prefixResourcePolynomial n h K + h*(6+3*K+2*n)*(10+3*K+3*n)

theorem binaryProgram_steps (fs : List Formula) (goal : Formula) (h K : Nat) :
    (binaryPrefixProgram fs goal h K).code.length ≤ binaryResourcePolynomial fs.length h K := by
  have pre := prefixProgram_steps fs goal h K
  have dec := decoder_steps fs.length h K
  simp only [binaryPrefixProgram,bindProgram_steps]
  unfold binaryResourcePolynomial decoderCodeBound at *
  rw [prefixResourcePolynomial_eq]
  omega

/-- Bounds the gate count and wire count of the binary prefix-marking circuit by the stated polynomial expressions in formula count, row count and carrier budget. -/
theorem _root_.DLDS.ProofSearch.polynomial_resources (fs : List Formula) (goal : Formula) (h K : Nat) :
    (binaryPrefixCircuit fs goal h K).length ≤ 4*binaryResourcePolynomial fs.length h K+1 ∧
    (binaryPrefixProgram fs goal h K).wires ≤
      h*(3+3*K+2*fs.length)+binaryResourcePolynomial fs.length h K+1 := by
  have steps := binaryProgram_steps fs goal h K
  have gates := (binaryPrefixProgram fs goal h K).gate_bound
  have bits := Nat.mul_le_mul_left h (binaryRowWidth_le fs.length K)
  constructor
  · unfold binaryPrefixCircuit; omega
  · rw [Program.wire_count]
    change h*binaryRowWidth fs.length K+_+1 ≤ _
    omega


end DLDS.ProofSearch.GridSearch
