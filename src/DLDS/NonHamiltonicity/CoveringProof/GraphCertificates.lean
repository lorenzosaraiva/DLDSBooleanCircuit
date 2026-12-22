import DLDS.NonHamiltonicity.SchemaWitness.FullTreeBounds

 

set_option maxHeartbeats 8000000
namespace DLDS.NonHamiltonicity.Covering
open DLDS.Flow DLDS.NonHamiltonicity.GraphProof DLDS.Compression.HorizontalCompressionInput
open PathGraph (Within)
open DLDS.Encoding.StoredPayload


/-- Complete graph-derived certificate with its terminal formula and polynomial bounds. -/
theorem isolated_certificate (g : HamiltonianContext.Positional.Graph) (w : Nat) (hw : Within g.n w)
    (isolated : ∀v, Within g.n v → ¬g.edge w v) :
    letI : DecidableRel g.edge := fun a b => Classical.propDecidable (g.edge a b)
    let n := g.n
    let f := graphGoal g
    let t := isolatedTree (adjacency g) n w
    let M := 3*n^3+9*n^2+9*n+3
    let F := (2*n+7)*(18*n^3+4*n^2+10*n+1)+n*(n*(2*n+11)+n+10)
    let d := ndTreeToGraph t
    let r := (encodeNDTreeAt t 0 1).root
    let k := ProductionRows.kernel (productions d)
    let c := Certificate.generateFor k d
    Valid d ∧ UniqueRootAt d r ∧ r.FORMULA=f ∧ d.NODES.length≤M ∧
      (∀ pos∈Positions.positions d, Positions.check k d c pos=true) ∧
      (c.rows.map (fun row => row.2.length)).sum ≤ 7*M ∧
      (DLDS.Encoding.BitCost.certificate.encode c).length ≤ fullTreeCertificateBound M F := by
  classical
  have spec := isolated_proof g w hw isolated
  have weights : weightsFit (formulaWeight (graphGoal g)) (isolatedTree (adjacency g) g.n w) := by
    rw [graphGoal_eq]
    exact (close_checked (isolated_body_checked _ _ _ hw
    (fun v hv e => isolated v hv ((data_edge g w v hw hv).mp e)))).2
  have bound := full_tree_certificate_bounds _ spec.1.formed spec.1.closed _ _ spec.2
    (fun f hf => (fit_vocabulary weights f hf).trans (goal_weight g))
  exact ⟨bound.1,ndTreeToGraph_uniqueRoot _,(encodeNDTreeAt_root_formula _ 0 1).trans spec.1.conclusion,
      (encodeNDTreeAt_nodes_length _ 0 1).le.trans spec.2,bound.2⟩


/-- Complete graph-derived certificate with its terminal formula and polynomial bounds. -/
theorem leaf_certificate (g : HamiltonianContext.Positional.Graph) (w u : Nat) (hw : Within g.n w) (hu : Within g.n u)
    (adjacent : g.edge w u) (only : ∀v, Within g.n v → g.edge w v → v=u) :
    letI : DecidableRel g.edge := fun a b => Classical.propDecidable (g.edge a b)
    let n := g.n
    let f := graphGoal g
    let t := leafTree (adjacency g) n w u
    let M := 12*n^3+5*n^2+9*n+3
    let F := (2*n+7)*(18*n^3+4*n^2+10*n+1)+n*(n*(2*n+11)+n+10)
    let d := ndTreeToGraph t
    let r := (encodeNDTreeAt t 0 1).root
    let k := ProductionRows.kernel (productions d)
    let c := Certificate.generateFor k d
    Valid d ∧ UniqueRootAt d r ∧ r.FORMULA=f ∧ d.NODES.length≤M ∧
      (∀ pos∈Positions.positions d, Positions.check k d c pos=true) ∧
      (c.rows.map (fun row => row.2.length)).sum ≤ 7*M ∧
      (DLDS.Encoding.BitCost.certificate.encode c).length ≤ fullTreeCertificateBound M F := by
  classical
  have spec := leaf_proof g w u hw hu adjacent only
  have weights : weightsFit (formulaWeight (graphGoal g)) (leafTree (adjacency g) g.n w u) := by
    rw [graphGoal_eq]
    exact (close_checked (leaf_body_checked _ _ _ _ g.atLeastThree hw hu
    (fun v hv e => only v hv ((data_edge g w v hw hv).mp e)))).2
  have bound := full_tree_certificate_bounds _ spec.1.formed spec.1.closed _ _ spec.2
    (fun f hf => (fit_vocabulary weights f hf).trans (goal_weight g))
  exact ⟨bound.1,ndTreeToGraph_uniqueRoot _,(encodeNDTreeAt_root_formula _ 0 1).trans spec.1.conclusion,
      (encodeNDTreeAt_nodes_length _ 0 1).le.trans spec.2,bound.2⟩


end DLDS.NonHamiltonicity.Covering
