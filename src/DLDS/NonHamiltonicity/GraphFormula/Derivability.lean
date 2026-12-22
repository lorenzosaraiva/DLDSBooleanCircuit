import DLDS.NonHamiltonicity.CertificateToGraph
import DLDS.NonHamiltonicity.PositionalProof.FiniteGraph

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional

/-- The formula of a graph: its hypotheses chained into the atom `q`. -/
noncomputable def schemaFormula (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) : Formula :=
  chain (schemaContext (@adjacency g (fun a b => Classical.propDecidable (g.edge a b))) g.n)
    (q canonicalNames)

theorem schemaFormula_eq (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) [inst : DecidableRel g.edge] :
    schemaFormula g = chain (schemaContext (adjacency g) g.n) (q canonicalNames) := by
  unfold schemaFormula
  rw [Subsingleton.elim (fun a b => Classical.propDecidable (g.edge a b)) inst]

private theorem checked_list (data : SourceGraphData) (ws : List SchemaWitness)
    (valid : ∀ w ∈ ws, WitnessValid data w) :
    contextCheckB data (ws.map (checkedFormula data)) ws = true := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    have head := valid w List.mem_cons_self
    have tail := ih (fun a ha => valid a (List.mem_cons_of_mem _ ha))
    simp [contextCheckB, formulaCheckB, formulaEqB_iff, head, tail]

theorem schema_context_checked (edge : Nat → Nat → Bool) (n : Nat) :
    ∃ ws, contextCheckB (source edge n) (schemaContext edge n) ws = true := by
  unfold schemaContext
  refine ⟨_, checked_list _ _ ?_⟩
  intro w mem
  exact of_decide_eq_true (List.mem_filter.mp mem).2

theorem no_cycle_of_schema_derivable (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph)
    (proof : DLDS.NaturalDeduction.Derives [] (schemaFormula g)) : ¬ HasHamiltonianCycle g := by
  classical
  rw [schemaFormula_eq] at proof
  obtain ⟨ws, checked⟩ := schema_context_checked (adjacency g) g.n
  have admissible := contextCheckB_sound (dataOf g) (data_checked g) _ ws checked
  exact fun cycle => DLDS.NonHamiltonicity.DerivationToGraph.closed_curried_derivation_rules_out_cycle
    _ _ _ admissible proof ((same_cycles g).mpr cycle)

/-- The positional schema formula is derivable from empty assumptions exactly when the graph has no Hamiltonian cycle. -/
theorem schema_derivable_iff (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) :
    DLDS.NaturalDeduction.Derives [] (schemaFormula g) ↔ ¬ HasHamiltonianCycle g := by
  classical
  refine ⟨no_cycle_of_schema_derivable g, ?_⟩
  intro noCycle
  rw [schemaFormula_eq]
  exact (graph_proof g noCycle).2.2.2.2.2.2


end DLDS.NonHamiltonicity
