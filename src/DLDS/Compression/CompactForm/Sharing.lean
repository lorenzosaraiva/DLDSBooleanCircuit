import DLDS.Compression.CompactForm.Bits

 

namespace DLDS.Compression.ContractionScan
open DLDS.Flow DLDS.Size DLDS.Size.SharingFamily DLDS.Size.CompactProof DLDS.Size.SharingPaths

open private compact_certificate_bits from DLDS.Compression.SharingPaths.StrictCertificate
open private projected_residual compressPairwise_projected_residual from DLDS.Compression.CompactForm.Bits

theorem _root_.DLDS.Size.SharingFamily.compressPairwise_size_bounds (k : Nat) :
    let t := DLDS.Size.SharingFamily.tree k
    let g := compressPairwiseCompact t
    let p : DLDS.Package := ⟨g,productions g,graphCertificate g⟩
    graphCertificateBits g p.certificate≤graphCertificateBound k ∧ Valid g ∧
      (∀ pos∈Positions.positions g,Positions.check (ProductionRows.kernel (productions g)) g p.certificate pos=true) ∧
      (∃ v∈g.NODES,Graph.neighborhood.outgoing v g=[] ∧ v.FORMULA=t.conclusion) ∧
      verifyGoal t.conclusion (DLDS.Encoding.encode p)=true ∧
      (verifyRun t.conclusion (DLDS.Encoding.encode p)).2≤
        receiverBudget (1+graphCertificateBound k+productionBitBound (graphCertificateBound k)+graphCertificateBound k) := by
  let t := DLDS.Size.SharingFamily.tree k
  have eq : compressPairwiseCompact t = (Compact.package k).graph := by
    change Compact.graphOf (compressPairwise t) = _
    rw [DLDS.Size.SharingFamily.compressPairwise_output]
    rfl
  have bits := compact_certificate_bits k (by
    intro w ha
    rw [←eq] at ha ⊢
    exact compressPairwise_projected_residual t w ha)
  dsimp only
  change _ ∧ Valid (compressPairwiseCompact t) ∧ _
  rw [eq]
  have valid := compact_valid k
  have goal := Compact.goal k
  obtain ⟨v,hv,term,formula⟩ := (Goal.hasRoot_iff ..).mp goal
  refine ⟨bits,valid,_root_.DLDS.Size.SharingFamily.strict_checks valid,
    ⟨v,hv,List.isEmpty_iff.mp term,formula⟩,?_,reconstructed_receiver_bound _ _ _ _ bits ⟨v,hv,formula⟩⟩
  rw [verifyGoal_encode]
  exact Bool.and_eq_true_iff.mpr ⟨(Certificate.check_iff ..).mpr (Certificate.generated_formation _ _ valid),goal⟩

/-- Strict checks, goal verification and receiver budgets for the compact sharing graph. -/
theorem _root_.DLDS.Size.SharingFamily.compressed_size_bounds (k : Nat) :
    let t := DLDS.Size.SharingFamily.tree k
    let g := compressCompact t
    let p : DLDS.Package := ⟨g,productions g,graphCertificate g⟩
    graphCertificateBits g p.certificate≤graphCertificateBound k ∧ Valid g ∧
      (∀ pos∈Positions.positions g,Positions.check (ProductionRows.kernel (productions g)) g p.certificate pos=true) ∧
      (∃ v∈g.NODES,Graph.neighborhood.outgoing v g=[] ∧ v.FORMULA=t.conclusion) ∧
      verifyGoal t.conclusion (DLDS.Encoding.encode p)=true ∧
      (verifyRun t.conclusion (DLDS.Encoding.encode p)).2≤
        receiverBudget (1+graphCertificateBound k+productionBitBound (graphCertificateBound k)+graphCertificateBound k) := by
  let t := DLDS.Size.SharingFamily.tree k
  have eq : compressCompact t = (Compact.package k).graph := by
    change Compact.graphOf (compress t) = _
    rw [DLDS.Size.SharingFamily.compressed_output]
    rfl
  have bits := compact_certificate_bits k (by
    intro w ha
    rw [←eq] at ha ⊢
    exact projected_residual t w ha)
  dsimp only
  change _ ∧ Valid (compressCompact t) ∧ _
  rw [eq]
  have valid := compact_valid k
  have goal := Compact.goal k
  obtain ⟨v,hv,term,formula⟩ := (Goal.hasRoot_iff ..).mp goal
  refine ⟨bits,valid,_root_.DLDS.Size.SharingFamily.strict_checks valid,
    ⟨v,hv,List.isEmpty_iff.mp term,formula⟩,?_,reconstructed_receiver_bound _ _ _ _ bits ⟨v,hv,formula⟩⟩
  rw [verifyGoal_encode]
  exact Bool.and_eq_true_iff.mpr ⟨(Certificate.check_iff ..).mpr (Certificate.generated_formation _ _ valid),goal⟩

/-- A degree-21 polynomial bounds the sharing-family graph and certificate bit budget. -/
theorem _root_.DLDS.Size.SharingFamily.compressed_bit_polynomial (k : Nat) : graphCertificateBound k ≤ 14523254352553062495867 * (k+1)^21 := by
  unfold graphCertificateBound PackageBounds.bitBound _root_.DLDS.Size.SharingChain.sparseRouteBound _root_.DLDS.Size.SharingChain.sparseAncestryBound _root_.DLDS.Flow.Compact.nodeBudget
    CoherentQuotient.familyF dependencyBits residualBits identifierBits
  ring_nf
  omega

end DLDS.Compression.ContractionScan
