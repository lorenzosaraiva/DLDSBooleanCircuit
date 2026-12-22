import DLDS.Flow.Certificate.Package.GraphProductionsBits
import DLDS.Flow.Certificate.FullCoverage.CliqueObstructions
import DLDS.Compression.LabelContext.Size

 

namespace DLDS.Size
open DLDS.Flow DLDS.Encoding.BitCost CompactProof

/-- Length of the concatenated graph and certificate encodings, including the graph embedded in the certificate. -/
def graphCertificateBits (d : Graph) (c : Certificate) :=
  (DLDS.Encoding.BitCost.graph.encode d).length + (DLDS.Encoding.BitCost.certificate.encode c).length

/-- Omitting the transmitted table saves exactly its encoded length. -/
theorem graphCertificateBits_add_productionList (p : DLDS.Package) :
    graphCertificateBits p.graph p.certificate + Cost.productionList p.productionList = (DLDS.Encoding.encode p).length := by
  change _ = (DLDS.Encoding.BitCost.package.encode p).length
  rw [graphCertificateBits,graph_length,certificate_length,package_length,Cost.package]
  omega


theorem reconstructed_receiver_bound (d : Graph) (c : Certificate) (goal : Formula) (S : Nat)
    (bound : graphCertificateBits d c ≤ S) (root : ∃ v ∈ d.NODES, v.FORMULA = goal) :
    let q : DLDS.Package := ⟨d,productions d,c⟩
    (DLDS.Flow.verifyRun goal (DLDS.Encoding.encode q)).2 ≤ DLDS.Flow.receiverBudget (1+S+productionBitBound S+S) := by
  let q : DLDS.Package := ⟨d,productions d,c⟩
  have gb : Cost.graph d ≤ S := by
    unfold graphCertificateBits at bound
    rw [graph_length] at bound
    omega
  have tb := productions_bits_le d S gb
  have encoded := graphCertificateBits_add_productionList q
  change graphCertificateBits d c + Cost.productionList (productions d) = _ at encoded
  obtain ⟨v,hv,eq⟩ := root
  have vb := VerifyCost.member_cost Cost.vertex d.NODES v hv
  have fg : Cost.formula goal ≤ S := by
    unfold Cost.graph at gb
    have gv : Cost.vertex v ≤ S := by omega
    unfold Cost.vertex at gv
    rw [eq] at gv
    omega
  apply (DLDS.Flow.verify_polynomial goal (DLDS.Encoding.encode q)).2.trans
  apply (show Monotone receiverBudget from fun _ _ h => by unfold receiverBudget; gcongr)
  change 1+(DLDS.Encoding.encode q).length+Cost.formula goal ≤ _
  omega


end DLDS.Size
