import DLDS.NonHamiltonicity.GraphFormula.Derivability

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.Encoding.BitCost

private def cost {α : Type} (f : α → Nat) (xs : List α) : Nat := (xs.map f).sum

@[simp] private theorem cost_nil {α : Type} (f : α → Nat) : cost f [] = 0 := rfl
@[simp] private theorem cost_cons {α : Type} (f : α → Nat) (x : α) (xs : List α) :
    cost f (x :: xs) = f x + cost f xs := rfl
@[simp] private theorem cost_append {α : Type} (f : α → Nat) (xs ys : List α) :
    cost f (xs ++ ys) = cost f xs + cost f ys := by simp [cost]
@[simp] private theorem cost_map {α β : Type} (f : β → Nat) (g : α → β) (xs : List α) :
    cost f (xs.map g) = cost (fun x => f (g x)) xs := by simp [cost, List.map_map, Function.comp_def]
@[simp] private theorem cost_flatMap {α β : Type} (f : β → Nat) (g : α → List β) (xs : List α) :
    cost f (xs.flatMap g) = cost (fun x => cost f (g x)) xs := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => simp [ih]
@[simp] private theorem cost_const {α : Type} (xs : List α) (k : Nat) :
    cost (fun _ => k) xs = xs.length * k := by
  induction xs with
  | nil => simp
  | cons _ _ ih => simp [ih, Nat.succ_mul, Nat.add_comm]

private theorem cost_filter {α : Type} (f : α → Nat) (p : α → Bool) (xs : List α) :
    cost f (xs.filter p) ≤ cost f xs := by
  induction xs with
  | nil => rfl
  | cons a l ih => cases e : p a <;> simp [e] <;> omega

private def flipNonedge : SchemaWitness → Option SchemaWitness
  | .nonedge i u v false => some (.nonedge i u v true)
  | _ => none

private theorem cost_with_flipped (f : SchemaWitness → Nat) (ws : List SchemaWitness) :
    cost f (ws ++ ws.filterMap flipNonedge) =
    cost (fun w => f w + ((flipNonedge w).map f).getD 0) ws := by
  rw [cost_append]
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    cases flipped : flipNonedge w <;> simp [flipped] at * <;> omega

private theorem full_cost_le (f : Formula → Nat) (edge : Nat → Nat → Bool) (n : Nat) :
    cost f (schemaContext edge n) ≤
      cost (fun w => f (checkedFormula (source edge n) w) +
        ((flipNonedge w).map (fun v => f (checkedFormula (source edge n) v))).getD 0)
        (PathGraph.schemaList n) := by
  unfold schemaContext
  rw [cost_map, ← cost_with_flipped]
  apply cost_filter

/-- Bounds the number of positional schema hypotheses by three times the cube of the vertex count plus three times the vertex count. -/
theorem schema_context_length (edge : Nat → Nat → Bool) (n : Nat) :
    (schemaContext edge n).length ≤ 3*n^3 + 3*n := by
  have bound := full_cost_le (fun _ => 1) edge n
  rw [cost_const, Nat.mul_one] at bound
  refine bound.trans ?_
  simp [PathGraph.schemaList, flipNonedge, vertices_length]
  ring_nf
  exact le_rfl

private theorem chain_nodes (fs : List Formula) (tail : Formula) :
    formulaNodes (chain fs tail) = cost (fun f => 1 + formulaNodes f) fs + formulaNodes tail := by
  induction fs with
  | nil => simp [chain]
  | cons _ _ ih => simp only [chain, formulaNodes, ih, cost_cons]; omega

private theorem cases_nodes (i : Nat) (vs : List Nat) :
    formulaNodes (casesFormula canonicalNames i vs) = vs.length * 4 + 3 := by
  simp [casesFormula, chain_nodes, x, q, orx, formulaNodes]

/-- Bounds the number of formula nodes in the positional schema by the displayed cubic polynomial in the vertex count. -/
theorem schema_formula_nodes (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) :
    formulaNodes (schemaFormula g) ≤ 18*g.n^3 + 4*g.n^2 + 10*g.n + 1 := by
  classical
  rw [schemaFormula_eq, chain_nodes]
  have bound := full_cost_le (fun f => 1 + formulaNodes f) (adjacency g) g.n
  have budget : cost (fun f => 1 + formulaNodes f) (schemaContext (adjacency g) g.n)
        ≤ 18*g.n^3 + 4*g.n^2 + 10*g.n := by
    refine bound.trans ?_
    simp [PathGraph.schemaList, flipNonedge, checkedFormula, cases_nodes, vertices_length,
      x, q, orx, formulaNodes]
    ring_nf
    exact le_rfl
  change _ + 1 ≤ _
  omega

end DLDS.NonHamiltonicity
