import DLDS.Flow.Routes.RouteFlow.Model

 

set_option linter.unusedSimpArgs false



namespace DLDS.Flow.Routes



/-- `v` applies ⊃E with one or more major/minor premise pairs. -/
def NodeElimShape (d : Graph) (v : Vertex) : Prop :=
  v.HYPOTHESIS = false ∧ (predsOf d v).isEmpty = false ∧
    elimPairsAt d v ≠ []

/--
 `v` applies ⊃I: a single premise `u` proving the consequent of an
    implication `v.FORMULA = α ⊃ β`, with no ⊃E pairing.
-/
def NodeIntroShape (d : Graph) (v : Vertex) : Prop :=
  ∃ (p : Deduction) (α β : Formula), v.HYPOTHESIS = false ∧
    Graph.neighborhood.incoming v d = [p] ∧
    v.FORMULA = Formula.implication α β ∧ p.START.FORMULA = β ∧
    elimPairsAt d v = []

def structuralValid (d : Graph) : Prop :=
  (∀ e ∈ d.EDGES, e.START.LEVEL = e.END.LEVEL + 1) ∧
  (∀ e ∈ d.EDGES, e.START ∈ d.NODES ∧ e.END ∈ d.NODES) ∧
  (∀ v ∈ d.NODES, Graph.neighborhood.incoming v d ≠ [] → Graph.neighborhood.outgoing v d ≠ [] →
     NodeElimShape d v ∨ NodeIntroShape d v)



lemma mem_mergeDependencies {a b : Dep} {x : Formula} :
    x ∈ mergeDependencies a b ↔ x ∈ a ∨ x ∈ b := by
  unfold mergeDependencies
  rw [mem_normalizeDep, List.mem_append]

lemma mem_depRemove {a : Dep} {α x : Formula} :
    x ∈ depRemove a α ↔ x ∈ a ∧ x ≠ α := by
  unfold depRemove
  rw [mem_normalizeDep]
  unfold List.removeAll
  rw [List.mem_filter]
  constructor
  · rintro ⟨hx, hne⟩
    exact ⟨hx, by simpa using hne⟩
  · rintro ⟨hx, hne⟩
    exact ⟨hx, by simpa using hne⟩






end DLDS.Flow.Routes
