import DLDS.Compression.SharingFamily.CombinedRoutesComplete

 


open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness
namespace DLDS.Flow

def check (p : DLDS.ReceiverPackage) : Bool := DLDS.Compression.Output.check p.productionList p.graph p.certificate

def checkGoal (goal : Formula) (p : DLDS.ReceiverPackage) : Bool :=
  check p && DLDS.hasGoal goal p.graph

def verifyGoal (goal : Formula) (bits : Bits) : Bool :=
  match Encoding.decode bits with
  | none => false
  | some p => checkGoal goal p

theorem checkGoal_iff (goal : Formula) (p : DLDS.ReceiverPackage) : checkGoal goal p = true ↔
    check p = true ∧ ∃ r ∈ p.graph.NODES,
      (Graph.neighborhood.outgoing r p.graph).isEmpty = true ∧ r.FORMULA = goal := by
  simp only [checkGoal,Bool.and_eq_true,DLDS.hasGoal,DLDS.Flow.Goal.hasRoot_iff]

theorem verifyGoal_iff (goal : Formula) (bits : Bits) : verifyGoal goal bits = true ↔
    ∃ p, Encoding.decode bits = some p ∧ checkGoal goal p = true := by
  unfold verifyGoal
  cases Encoding.decode bits <;> simp

theorem verifyGoal_encode (goal : Formula) (p : DLDS.ReceiverPackage) :
    verifyGoal goal (Encoding.encode p) = checkGoal goal p := by
  simp only [verifyGoal,Encoding.decode,Encoding.encode,DLDS.Encoding.BitCost.package_roundtrip]


end DLDS.Flow


open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness
namespace DLDS.Flow


end DLDS.Flow
