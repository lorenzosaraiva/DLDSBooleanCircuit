import DLDS.NonHamiltonicity.GraphFormula.Certificates
import DLDS.NonHamiltonicity.GraphFormula.Size
import DLDS.NonHamiltonicity.PositionalProof.Dimensions

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
open CliqueIsolate (bodyCatalogue body_catalogue_length covered_formulas)

theorem schema_tree_dimensions (edge : Nat → Nat → Bool) (n : Nat) :
    (schemaTree edge n).height ≤ (n+3)^2 + 4 + (3*n^3+3*n) ∧
    (DLDS.Compression.CoherentQuotient.vocabulary (schemaTree edge n)).card ≤ 7*(n+2)^4 + (3*n^3+3*n) := by
  let ctx := schemaContext edge n
  let t := body edge n
  have premises := schema_context_length edge n
  constructor
  · rw [schemaTree, closeOver_height]
    exact Nat.add_le_add (body_height edge n) premises
  · cases n with
    | zero =>
      apply (vocabulary_le_nodes _).trans
      change 3 ≤ 7*(0+2)^4+(3*0^3+3*0)
      decide
    | succ n =>
      have covered := body_covered edge (n+1) (by omega)
      have allFormulas := DLDS.Size.SharingFamily.prefix_catalogue ctx (bodyCatalogue (n+1)) t
        (covered_formulas _ covered)
      have incl : DLDS.Compression.CoherentQuotient.vocabulary (schemaTree edge (n+1)) ⊆
          (DLDS.Size.SharingFamily.prefixCatalogue ctx t ++ bodyCatalogue (n+1)).toFinset := by
        intro f mem
        obtain ⟨v, listed, rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp mem)
        exact List.mem_toFinset.mpr (allFormulas 0 1 v listed)
      have prefixLength (fs : List Formula) : (DLDS.Size.SharingFamily.prefixCatalogue fs t).length = fs.length := by
        induction fs <;> simp_all [DLDS.Size.SharingFamily.prefixCatalogue]
      have bound := (Finset.card_le_card incl).trans (List.toFinset_card_le _)
      rw [List.length_append, prefixLength, body_catalogue_length] at bound
      change ctx.length ≤ _ at premises
      omega

/-- For a graph with no Hamiltonian cycle, gives the closed positional schema tree and the corresponding graph-validity witness. -/
theorem schema_tree_flow_witness_with (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) (noCycle : ¬ DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g) :
    letI : DecidableRel g.edge := fun a b => Classical.propDecidable (g.edge a b)
    let t := schemaTree (adjacency g) g.n
    let d := ndTreeToGraph t
    let r := (encodeNDTreeAt t 0 1).root
    DLDS.Flow.ValidOnGraph d ∧ UniqueRootAt d r ∧ r.FORMULA = schemaFormula g ∧
      t.height ≤ (g.n+3)^2 + 4 + (3*g.n^3+3*g.n) ∧
      (DLDS.Compression.CoherentQuotient.vocabulary t).card ≤ 7*(g.n+2)^4 + (3*g.n^3+3*g.n) := by
  classical
  let t := schemaTree (adjacency g) g.n
  obtain ⟨formed, closed, goal⟩ := schema_tree_proof g noCycle
  exact ⟨DLDS.Flow.ValidOnGraph.tree_accepted t formed closed, ndTreeToGraph_uniqueRoot t,
    (encodeNDTreeAt_root_formula t 0 1).trans goal, schema_tree_dimensions _ _⟩

end DLDS.NonHamiltonicity
