import DLDS.NonHamiltonicity.PositionalProof.Adjacency
import DLDS.NonHamiltonicity.PositionalProof.ClosedFormula

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional
open PathGraph (Within)

theorem transport_cycle (g g' : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) (dimension : g.n=g'.n)
    (edges : ∀ u v, Within g.n u → Within g.n v → g.edge u v → g'.edge u v) :
    HasHamiltonianCycle g → HasHamiltonianCycle g' := by
  rintro ⟨cycle⟩
  refine ⟨⟨cycle.vertexAt,?_,?_,?_,?_,?_⟩⟩
  · simpa only [←dimension] using cycle.bounds
  · simpa only [←dimension] using cycle.distinct
  · simpa only [←dimension] using cycle.covers
  · simpa only [←dimension] using cycle.closingEquality
  · intro i lo hi
    rw [←dimension] at hi
    apply edges _ _ (cycle.bounds i lo hi) _ (cycle.steps i lo hi)
    by_cases last : i=g.n
    · rw [last,cycle.closingEquality]
      exact cycle.bounds 1 (by omega) (by have := g.atLeastThree; omega)
    · exact cycle.bounds (i+1) (by omega) (by omega)

variable (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) [DecidableRel g.edge]
def adjacency : Nat → Nat → Bool := fun u v => decide (g.edge u v)

theorem adjacency_symmetric (u v : Nat) : adjacency g u v=adjacency g v u := by
  apply Bool.eq_iff_iff.mpr
  simp only [adjacency,decide_eq_true_eq]
  exact ⟨g.symmetric u v,g.symmetric v u⟩

def dataOf := source (adjacency g) g.n
theorem data_checked : graphCheckB (dataOf g)=true := source_checked _ _ g.atLeastThree

theorem data_edge (u v : Nat) (hu : Within g.n u) (hv : Within g.n v) :
    sourceEdge (dataOf g) u v ↔ g.edge u v := by
  by_cases eq : u=v
  · subst v
    exact iff_of_false ((formalGraph _ (data_checked g)).irreflexive u) (g.irreflexive u)
  · rw [dataOf,source_edge,symmetric_edge _ _ u v (fun a _ b _ => adjacency_symmetric g a b)
      ((vertices_member ..).mpr hu) ((vertices_member ..).mpr hv) eq]
    simp [adjacency]

theorem same_cycles : HasHamiltonianCycle (formalGraph (dataOf g) (data_checked g)) ↔
    HasHamiltonianCycle g := by
  constructor
  · exact transport_cycle _ _ rfl (fun u v hu hv => (data_edge g u v hu hv).mp)
  · exact transport_cycle _ _ rfl (fun u v hu hv => (data_edge g u v hu hv).mpr)

theorem graph_body : body (graphEdge (adjacency g) g.n) g.n=body (adjacency g) g.n := by
  apply apply_cases_congr
  exact branch_congr _ _ _ (fun u hu v hv diff => symmetric_edge _ _ u v
    (fun a _ b _ => adjacency_symmetric g a b) hu hv diff) _ []

theorem graph_proof (noCycle : ¬HasHamiltonianCycle g) :
    let b := body (adjacency g) g.n
    let t := tree (adjacency g) g.n
    let data := dataOf g
    t.wellFormedB=true ∧ t.dependencies=[] ∧ t.conclusion=chain b.dependencies (q canonicalNames) ∧
    graphCheckB data=true ∧ contextCheckB data b.dependencies (contextWitnesses (adjacency g) g.n)=true ∧
    DLDS.NaturalDeduction.Derives [] (chain b.dependencies (q canonicalNames)) ∧
    DLDS.NaturalDeduction.Derives [] (chain (schemaContext (adjacency g) g.n) (q canonicalNames)) := by
  have nh := fun h => noCycle ((same_cycles g).mp h)
  have facts := generated_derivation (adjacency g) g.n g.atLeastThree nh
  dsimp only at facts ⊢
  rw [graph_body,undirected_tree _ _ (fun a _ b _ => adjacency_symmetric g a b)] at facts
  exact ⟨facts.1,facts.2.1,facts.2.2.1,facts.2.2.2.1,facts.2.2.2.2.1,facts.2.2.2.2.2,
    full_context_derivation _ _ g.atLeastThree nh⟩

theorem proof_check_iff :
    contextCheckB (dataOf g) (body (adjacency g) g.n).dependencies
      (contextWitnesses (adjacency g) g.n)=true ↔ ¬HasHamiltonianCycle g := by
  rw [←graph_body, dataOf,checked_iff_no_cycle _ _ g.atLeastThree]
  exact not_congr (same_cycles g)
end DLDS.NonHamiltonicity
