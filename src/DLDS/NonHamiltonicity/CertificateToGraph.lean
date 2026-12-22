import DLDS.NonHamiltonicity.ContextAdequacy

 



namespace DLDS.NonHamiltonicity.DerivationToGraph

theorem truth_tail_of_chain (value : String → Prop) (context : List Formula)
    (tail : Formula) (truth : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Truth value (DLDS.NonHamiltonicity.HamiltonianContext.Positional.chain context tail))
    (assumptions : ∀ a, a ∈ context → DLDS.NonHamiltonicity.HamiltonianContext.Positional.Truth value a) :
    DLDS.NonHamiltonicity.HamiltonianContext.Positional.Truth value tail := by
  induction context with
  | nil => exact truth
  | cons a rest ih =>
      apply ih (truth (assumptions a (by simp)))
      intro f member
      exact assumptions f (by simp [member])

theorem closed_curried_derivation_rules_out_cycle
    (sourceGraph : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) (names : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Names)
    (context : List Formula)
    (admitted : DLDS.NonHamiltonicity.HamiltonianContext.Positional.ContextAdmissible sourceGraph names context)
    (derivation : DLDS.NaturalDeduction.Derives [] (DLDS.NonHamiltonicity.HamiltonianContext.Positional.chain context (DLDS.NonHamiltonicity.HamiltonianContext.Positional.q names))) :
    ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle sourceGraph := by
  rintro ⟨cycle⟩
  have truth := DLDS.NonHamiltonicity.HamiltonianContext.Positional.derives_truth (DLDS.NonHamiltonicity.HamiltonianContext.Positional.valuation names cycle)
    derivation (by simp)
  have falseQ := truth_tail_of_chain _ context _ truth
    (fun a member => DLDS.NonHamiltonicity.HamiltonianContext.Positional.admissible_true names cycle (admitted a member))
  exact (DLDS.NonHamiltonicity.HamiltonianContext.Positional.valuation_encode names cycle .result).mp falseQ


end DLDS.NonHamiltonicity.DerivationToGraph
