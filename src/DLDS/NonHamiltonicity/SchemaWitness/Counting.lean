import DLDS.NonHamiltonicity.GraphProof.PathInput
import DLDS.NonHamiltonicity.PositionalProof.OrderWidth
import DLDS.NonHamiltonicity.PositionalProof.Specializations
import DLDS.NonHamiltonicity.SchemaWitness.Dimensions

 

section
namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
open DLDS.Size.ContextCertificate DLDS.Size.CrossCertificate

theorem schema_path_order_width (edge : Nat → Nat → Bool) (n : Nat) (vs : List Nat)
    (unique : vs.Nodup) (listed : ∀ v ∈ vs, v ∈ vertices n) (small : vs.length < n) :
    (pathOrders edge vs).card ≤ _root_.DLDS.Size.contextWidth (schemaTree edge n) := by
  have upper := formula_layer_le_width (schemaTree edge n)
    ((schemaContext edge n).length + CliqueIsolate.descent vs) result
  rw [schemaTree, close_formula_layer] at upper
  exact (path_order_layer edge n vs unique listed small).trans upper


private theorem layer_size (t : DLDS.NaturalDeduction.Tree) (level : Nat) (f : Formula) :
    (formulaContexts t level f).card ≤ t.nodeCount := by
  induction level generalizing t with
  | zero =>
    have one := root_formula_contexts_bound t f
    cases t <;> simp only [DLDS.NaturalDeduction.Tree.nodeCount] <;> omega
  | succ level ih =>
    cases t with
    | hyp => simp [formulaContexts, DLDS.NaturalDeduction.Tree.nodeCount]
    | intro a b child =>
      simpa only [formulaContexts, DLDS.NaturalDeduction.Tree.nodeCount] using
        (show (formulaContexts child level f).card ≤ child.nodeCount + 1 by
          have := ih child
          omega)
    | elim a b major minor =>
      have both := Finset.card_union_le (formulaContexts major level f) (formulaContexts minor level f)
      have left := ih major
      have right := ih minor
      simp only [formulaContexts, DLDS.NaturalDeduction.Tree.nodeCount]
      omega

theorem context_width_le_nodeCount (t : DLDS.NaturalDeduction.Tree) : _root_.DLDS.Size.contextWidth t ≤ t.nodeCount := by
  unfold _root_.DLDS.Size.contextWidth
  apply Finset.sup_le
  intro key member
  exact layer_size t key.1 key.2

/-- Relates the count of path orderings on a listed duplicate-free partial vertex list to the size of the positional schema witness. -/
theorem schema_order_nodes (edge : Nat → Nat → Bool) (n : Nat) (vs : List Nat)
    (unique : vs.Nodup) (listed : ∀ v ∈ vs, v ∈ vertices n) (small : vs.length < n) :
    let t := schemaTree edge n
    (pathOrders edge vs).card ≤ t.nodeCount ∧
      (pathOrders edge vs).card ≤ (ndTreeToGraph t).NODES.length := by
  have lower := (schema_path_order_width edge n vs unique listed small).trans (context_width_le_nodeCount _)
  exact ⟨lower, (encodeNDTreeAt_nodes_length (schemaTree edge n) 0 1) ▸ lower⟩

/-- On the clique with an isolated vertex, the positional schema tree and its graph encoding satisfy the stated factorial lower bounds. -/
theorem schema_clique_factorial_nodes (k : Nat) :
    let t := schemaTree (CliqueIsolate.adjacent (k+1)) (k+1)
    k.factorial ≤ t.nodeCount ∧ k.factorial ≤ (ndTreeToGraph t).NODES.length := by
  simpa only [clique_order_count] using schema_order_nodes (CliqueIsolate.adjacent (k+1))
    (k+1) (vertices k) (CliqueIsolate.vertices_nodup k)
    (fun v member => List.mem_cons_of_mem _ member) (by rw [vertices_length]; omega)

/-- Bounds the positional tree and its graph encoding by the stated function of the vertex count. -/
theorem schema_node_upper (edge : Nat → Nat → Bool) (n : Nat) :
    let t := schemaTree edge n
    let bound := 2^((n+3)^2 + 5) + 3*n^3 + 3*n
    t.nodeCount ≤ bound ∧ (ndTreeToGraph t).NODES.length ≤ bound := by
  let t := schemaTree edge n
  have branchBound := DLDS.Flow.PastErasure.tree_binary_bound (body edge n)
  have power := Nat.pow_le_pow_right (by decide : 0 < 2)
    (show (body edge n).height+1 ≤ (n+3)^2+5 by have := body_height edge n; omega)
  have length := schema_context_length edge n
  have upper : t.nodeCount ≤ 2^((n+3)^2+5)+3*n^3+3*n := by
    rw [show t.nodeCount = (body edge n).nodeCount + (schemaContext edge n).length from closeOver_nodeCount _ _]
    omega
  exact ⟨upper, (encodeNDTreeAt_nodes_length t 0 1) ▸ upper⟩

end DLDS.NonHamiltonicity

end
section
namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

theorem schema_empty_nodes (n : Nat) :
    (ndTreeToGraph (schemaTree (fun _ _ => false) n)).NODES.length ≤
      3*n^3 + 8*n^2 + 13*n + 6 := by
  let edge : Nat → Nat → Bool := fun _ _ => false
  have core : (body edge n).nodeCount ≤ 8*n^2+10*n+6 := by
    by_cases one : n = 1
    · subst n
      decide
    · have eq := (independent_exactly n).mpr one
      have bound := EmptyGraph.tree_nodes_bound n
      rw [← eq, tree, closeDependencies, closeOver_nodeCount] at bound
      change (body edge n).nodeCount + _ ≤ _ at bound
      omega
  change (encodeNDTreeAt (schemaTree edge n) 0 1).nodes.length ≤ _
  rw [encodeNDTreeAt_nodes_length, schemaTree, closeOver_nodeCount]
  have extra := schema_context_length edge n
  omega

theorem schema_path_nodes (n : Nat) :
    (ndTreeToGraph (schemaTree PathGraph.adjacent n)).NODES.length ≤
      32*(n+1)^4 + 3*n^3 + 3*n := by
  have core := PathGraph.tree_nodes_bound n
  rw [← path_tree, tree, closeDependencies, closeOver_nodeCount] at core
  change (encodeNDTreeAt (schemaTree PathGraph.adjacent n) 0 1).nodes.length ≤ _
  rw [encodeNDTreeAt_nodes_length, schemaTree, closeOver_nodeCount]
  have extra := schema_context_length PathGraph.adjacent n
  omega

end DLDS.NonHamiltonicity

end
