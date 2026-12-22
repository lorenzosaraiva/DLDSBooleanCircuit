import DLDS.NonHamiltonicity.GraphFormula.Certificates

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
open PathGraph (Within)

theorem schema_source_congr (e f : Nat → Nat → Bool) (n : Nat)
    (same : ∀ u∈vertices n, ∀ v∈vertices n, u≠v → e u v=f u v) :
    source e n = source f n := by
  unfold source pairs
  congr 1
  apply List.filter_congr
  intro pair mem
  obtain ⟨u,v⟩ := pair
  obtain ⟨hu,hv⟩ := List.mem_product.mp mem
  by_cases lt : u < v
  · have normalize (a : Nat) (m : a∈List.range' 1 n) : a∈vertices n := by
      rw [vertices_reverse]
      exact List.mem_reverse.mpr m
    simp [lt, same u (normalize u hu) v (normalize v hv) (Nat.ne_of_lt lt)]
  · simp [lt]

theorem schema_tree_congr (e f : Nat → Nat → Bool) (n : Nat)
    (same : ∀ u∈vertices n, ∀ v∈vertices n, u≠v → e u v=f u v) :
    schemaTree e n = schemaTree f n := by
  have roots : body e n = body f n :=
    apply_cases_congr _ _ _ _ _ (branch_congr e f n same _ [])
  unfold schemaTree schemaContext
  rw [schema_source_congr e f n same, roots]

theorem empty_graph_schema (n : Nat) (enough : 3 ≤ n) :
    let g := formalGraph (EmptyGraph.source n) (EmptyGraph.graph_checked n enough)
    letI : DecidableRel g.edge := fun a b => Classical.propDecidable (g.edge a b)
    schemaTree (adjacency g) n = schemaTree (fun _ _ => false) n := by
  apply schema_tree_congr
  intro u hu v hv ne
  simp [adjacency, formalGraph, sourceEdge, EmptyGraph.source]

theorem path_graph_schema (n : Nat) (enough : 3 ≤ n) :
    let g := formalGraph (PathGraph.source n) (PathGraph.source_checked n enough)
    letI : DecidableRel g.edge := fun a b => Classical.propDecidable (g.edge a b)
    schemaTree (adjacency g) n = schemaTree PathGraph.adjacent n := by
  apply schema_tree_congr
  intro u hu v hv ne
  apply Bool.eq_iff_iff.mpr
  simpa only [adjacency, decide_eq_true_eq] using
    (PathGraph.source_edge n u v ((vertices_member ..).mp hu) ((vertices_member ..).mp hv))

end DLDS.NonHamiltonicity
