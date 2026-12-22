import DLDS.ProofSearch.GridSearch.PrefixCircuit
import DLDS.ProofSearch.GridSearch.RowBounds

 

section
namespace DLDS.ProofSearch.GridSearch
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared

theorem saved_slots_small (fs : List Formula) (h K j : Nat) (i : Fin K) :
    (symbolicState (savedFields fs h K j) i).SizeBound 1 :=
  ⟨Nat.le_refl _, fun _ => Nat.le_refl _, fun _ => Nat.le_refl _⟩

theorem frameAcceptance_size (fs : List Formula) (goal : Formula) (h K j : Nat) :
    (frameAcceptance fs goal h K j).size ≤ finalCheckBound fs.length K := by
  have all := size_any ((List.finRange K).map fun k =>
    acceptanceExpression fs goal (symbolicState (savedFields fs h K j) k))
    (5+10*fs.length) (by
      intro x hx; obtain ⟨i, _, rfl⟩ := List.mem_map.mp hx
      exact acceptance_size fs goal _ (saved_slots_small fs h K j i))
  simp only [List.length_map, List.length_finRange, savedFields] at all
  simp only [frameAcceptance, Expr.size, savedFields]
  unfold finalCheckBound
  simp only [show 4+(5+10*fs.length) = 9+10*fs.length by omega] at all
  omega

theorem prefixExpression_size (fs : List Formula) (goal : Formula) (h K : Nat) :
    (prefixExpression fs goal h K).size ≤
      1+(h+1)*(4+finalCheckBound fs.length K) := by
  simpa [prefixExpression] using
    size_any ((List.finRange (h+1)).map fun j => frameAcceptance fs goal h K j.val)
      (finalCheckBound fs.length K) (by
        intro e he
        obtain ⟨j, _, rfl⟩ := List.mem_map.mp he
        exact frameAcceptance_size fs goal h K j.val)

/-- An explicit polynomial with an independent carrier budget. -/
def prefixCodeBound (n h K : Nat) : Nat :=
  stateWidth n K*(1+h*rowBound n K)+1+(h+1)*(4+finalCheckBound n K)

theorem prefixProgram_steps (fs : List Formula) (goal : Formula) (h K : Nat) :
    (prefixProgram fs goal h K).code.length ≤ prefixCodeBound fs.length h K := by
  have prev := finalFrame_steps fs h K
  have final := prefixExpression_size fs goal h K
  have emit := expression_steps (width fs.length h K)
    (prefixExpression fs goal h K) (finalFrame fs h K).code
  change (assemble _ _).length ≤ _
  rw [assemble_length, Array.length_toList]
  unfold prefixCodeBound
  omega


end DLDS.ProofSearch.GridSearch

end
section
namespace DLDS.ProofSearch.GridSearch
/-- The explicit polynomial used to bound the prefix circuit, with arguments for the formula count, row count and carrier budget. -/
def prefixResourcePolynomial (n h K : Nat) : Nat :=
    10000*n^5*h*K^2 +
    10000*n^4*h*K^3 +
    10000*n^5*h*K +
    92000*n^4*h*K^2 +
    15000*n^3*h*K^3 +
    89000*n^4*h*K +
    135500*n^3*h*K^2 +
    15000*n^2*h*K^3 +
    5000*n^4*h +
    162500*n^3*h*K +
    157000*n^2*h*K^2 +
    36000*n*h*K^3 +
    39500*n^3*h +
    168600*n^2*h*K +
    272950*n*h*K^2 +
    15500*h*K^3 +
    39750*n^2*h +
    184137*n*h*K +
    122350*h*K^2 +
    42675*n*h +
    12*n*K +
    150460*h*K +
    43609*h +
    10*K +
    10

theorem prefixResourcePolynomial_eq (n h K : Nat) :
    prefixResourcePolynomial n h K = prefixCodeBound n h K := by
  unfold prefixResourcePolynomial prefixCodeBound stateWidth slotWidth rowBound modeBound stepBound
    dependencyBound validityBound operationBound relationBound relationInputBound
    equalityBound selectionBound _root_.DLDS.selectorFieldBound finalCheckBound
  ring

end DLDS.ProofSearch.GridSearch

end
