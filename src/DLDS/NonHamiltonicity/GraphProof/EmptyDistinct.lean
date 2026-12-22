import DLDS.NonHamiltonicity.GraphProof.EmptyProof

 

set_option linter.unusedSimpArgs false
namespace DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional
@[simp] theorem position_eq_position (i u j v : Nat) :
 position i u=position j v ↔ i=j ∧ u=v := by
 change Formula.atom _=Formula.atom _ ↔ _
 simp only [Formula.atom.injEq,canonicalNames,encodeTag_injective.eq_iff]
 simp
@[simp] theorem result_ne_position (i v : Nat) : result ≠ position i v := by
 exact fun h => DLDS.NonHamiltonicity.HamiltonianContext.Positional.result_position_disjoint i v (Formula.atom.inj h)
@[simp] theorem result_ne_totality (i : Nat) : result ≠ totality i := by
 exact fun h => DLDS.NonHamiltonicity.HamiltonianContext.Positional.result_case_disjoint i (Formula.atom.inj h)
@[simp] theorem position_ne_totality (i v j : Nat) : position i v ≠ totality j := by
 exact fun h => DLDS.NonHamiltonicity.HamiltonianContext.Positional.position_case_disjoint i v j (Formula.atom.inj h)
@[simp] theorem position_ne_result (i v : Nat) : position i v ≠ result := Ne.symm (result_ne_position i v)
@[simp] theorem totality_ne_result (i : Nat) : totality i ≠ result := Ne.symm (result_ne_totality i)
@[simp] theorem totality_ne_position (i j v : Nat) : totality i ≠ position j v := Ne.symm (position_ne_totality j v i)
@[simp] theorem choices_zero (i : Nat) : choices i (vertices 0)=totality i >> result := rfl
@[simp] theorem choices_succ (i n : Nat) :
 choices i (vertices (n+1))=(position i (n+1) >> result) >> choices i (vertices n) := rfl

@[simp] theorem choices_ne_result (i n : Nat) : choices i (vertices n) ≠ result := by
 cases n <;> simp [result,DLDS.NonHamiltonicity.HamiltonianContext.Positional.q]
@[simp] theorem choices_ne_totality (i n j : Nat) : choices i (vertices n) ≠ totality j := by
 cases n <;> simp [totality,orx]
@[simp] theorem choices_ne_position (i n j v : Nat) : choices i (vertices n) ≠ position j v := by
 cases n <;> simp [position,x]
@[simp] theorem choices_ne_position_imp (i n j v : Nat) (f : Formula) :
 choices i (vertices n) ≠ position j v >> f := by
 cases n <;> simp [position,x,totality,orx,canonicalNames,encodeTag_injective.eq_iff]
@[simp] theorem position_imp_ne_choices (i n j v : Nat) (f : Formula) :
 position j v >> f ≠ choices i (vertices n) := Ne.symm (choices_ne_position_imp i n j v f)
@[simp] theorem result_ne_choices (i n : Nat) : result ≠ choices i (vertices n) := Ne.symm (choices_ne_result i n)
@[simp] theorem position_ne_choices (i n j v : Nat) : position j v ≠ choices i (vertices n) := Ne.symm (choices_ne_position i n j v)


end DLDS.NonHamiltonicity.GraphProof
