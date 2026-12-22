import DLDS.NonHamiltonicity.RulesAlone.PhaseTransition

/-!
The graph hypothesis supplies a closed tree for each generator. The two phases establish
acceptance by the rules alone, so compression of the generated proof returns exactly the graph
produced by those rules.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression HamiltonianContext.Positional

theorem acceptance_of_preservation (keep : ∀ key ∈ ruleNames, PreservesInvariant key) :
    (∀ (g : HamiltonianContext.Positional.Graph) [DecidableRel g.edge],
      ¬ HasHamiltonianCycle g →
      ∃ t : DLDS.NaturalDeduction.Tree,
        DLDS.NonHamiltonicity.generate? (adjacency g) g.n = some t ∧
        accepted t (compressRules t) = true) ∧
    (∀ (g : HamiltonianContext.Positional.Graph) [DecidableRel g.edge],
      ¬ HasHamiltonianCycle g →
      let t := DLDS.NonHamiltonicity.schemaTree (adjacency g) g.n
      accepted t (compressRules t) = true) ∧
    (∀ (g : HamiltonianContext.Positional.Graph) [DecidableRel g.edge],
      ¬ HasHamiltonianCycle g →
      let t := DLDS.NonHamiltonicity.Covering.naiveTree (adjacency g) g.n
      accepted t (compressRules t) = true) := by
  refine ⟨?_,?_,?_⟩
  · intro g dec neg
    exact ⟨_,generated_tree g neg,generated_family_accepted keep ⟨g,dec,neg,.inl rfl⟩⟩
  · intro g dec neg
    exact generated_family_accepted keep ⟨g,dec,neg,.inr (.inl rfl)⟩
  · intro g dec neg
    exact generated_family_accepted keep ⟨g,dec,neg,.inr (.inr rfl)⟩

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity
open Compression HamiltonianContext.Positional RulesAlone

theorem rules_accepted :
  ∀ (g : HamiltonianContext.Positional.Graph) [DecidableRel g.edge],
    ¬ HasHamiltonianCycle g →
    ∃ t : DLDS.NaturalDeduction.Tree,
      DLDS.NonHamiltonicity.generate? (adjacency g) g.n = some t ∧
      accepted t (compressRules t) = true :=
  (acceptance_of_preservation all_rules_preserve).1

theorem schema_rules_accepted :
  ∀ (g : HamiltonianContext.Positional.Graph) [DecidableRel g.edge],
    ¬ HasHamiltonianCycle g →
    let t := DLDS.NonHamiltonicity.schemaTree (adjacency g) g.n
    accepted t (compressRules t) = true :=
  (acceptance_of_preservation all_rules_preserve).2.1

theorem Covering.rules_accepted :
  ∀ (g : HamiltonianContext.Positional.Graph) [DecidableRel g.edge],
    ¬ HasHamiltonianCycle g →
    let t := DLDS.NonHamiltonicity.Covering.naiveTree (adjacency g) g.n
    accepted t (compressRules t) = true :=
  (acceptance_of_preservation all_rules_preserve).2.2

theorem compress_eq_compressRules (g : HamiltonianContext.Positional.Graph)
    [DecidableRel g.edge] (noCycle : ¬ HasHamiltonianCycle g)
    (t : DLDS.NaturalDeduction.Tree) (generated : generate? (adjacency g) g.n = some t) :
    Compression.compress t = Compression.compressRules t := by
  obtain ⟨u, hu, accepted⟩ := rules_accepted g noCycle
  have eq : u = t := Option.some.inj (hu.symm.trans generated)
  subst u
  exact Compression.compress_eq_compressRules_of_accepted t accepted

end DLDS.NonHamiltonicity
