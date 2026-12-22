import DLDS.Compression.ContractionScan.History
import DLDS.Compression.ContractionScan.Sharing
import DLDS.Compression.ContractionScan.RouteBounds

 

namespace DLDS.Compression.ContractionScan
open DLDS.Size DLDS.Flow DLDS.Size.CompactProof DLDS.Encoding.BitCost
open DLDS.Size.SharingPaths
open DLDS.Size.SharingFamily (graphCertificate)


theorem _root_.DLDS.Compression.compressPairwise_certificate_bounds (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let g := compressPairwise t
    let c := graphCertificate g
    let n := t.nodeCount
    let bits := graphCertificateBits g c
    (∀ pos∈Positions.positions g,Positions.check (ProductionRows.kernel (productions g)) g c pos=true) ∧
    routeCount c ≤ g.NODES.length * 2^(g.NODES.map Vertex.FORMULA).toFinset.card * (1+FlowSize.wordTotal g) ∧
    routeCount c ≤ n*2^n*(2*n+2)^(2*n) ∧
    (verifyRun t.conclusion (DLDS.Encoding.encode ⟨g,productions g,c⟩)).2 ≤ receiverBudget (1+bits+productionBitBound bits+bits) := by
  obtain ⟨ok,v,hv,eq⟩ := compressPairwise_valid t wf closed
  exact ⟨_root_.DLDS.Size.SharingFamily.strict_checks ok,complete_routes ok,compressPairwise_complete_routes_input t wf closed,
    reconstructed_receiver_bound _ _ _ _ (Nat.le_refl _) ⟨v,hv.1,eq⟩⟩

theorem _root_.DLDS.Compression.compress_certificate_bounds (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let g := compress t
    let c := graphCertificate g
    let n := t.nodeCount
    let bits := graphCertificateBits g c
    (∀ pos∈Positions.positions g,Positions.check (ProductionRows.kernel (productions g)) g c pos=true) ∧
    routeCount c ≤ g.NODES.length * 2^(g.NODES.map Vertex.FORMULA).toFinset.card * (1+FlowSize.wordTotal g) ∧
    routeCount c ≤ n*2^n*(2*n+2)^(2*n) ∧
    (verifyRun t.conclusion (DLDS.Encoding.encode ⟨g,productions g,c⟩)).2 ≤ receiverBudget (1+bits+productionBitBound bits+bits) := by
  by_cases rulesAccepted : accepted t (compressRules t) = true
  ·
    obtain ⟨ok,v,hv,eq⟩ := compress_valid t wf closed
    exact ⟨_root_.DLDS.Size.SharingFamily.strict_checks ok,complete_routes ok,complete_routes_input t wf closed,
      reconstructed_receiver_bound _ _ _ _ (Nat.le_refl _) ⟨v,hv.1,eq⟩⟩
  · simp only [compress_eq_compressPairwise_of_not_accepted t rulesAccepted] at *
    exact compressPairwise_certificate_bounds t wf closed
open DLDS.Size.VerifyCost DLDS.Size.CheckerCost


end DLDS.Compression.ContractionScan

