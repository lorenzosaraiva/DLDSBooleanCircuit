import DLDS.Flow.Certificate.OccurrenceCoverage.HypothesisContexts
import DLDS.Compression.AncestralBounds.HeightBounds
import DLDS.Flow.Certificate.Package.GuardedIncidence
import DLDS.Compression.SharingPaths.PolynomialChain


open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Compression.HorizontalCompressionInput DLDS.Flow.AuthorizedPlacement
open DLDS.Flow.CertificatePlacement DLDS.Flow.OccurrenceCoverage DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Size.CrossCertificate
namespace DLDS.Size.CompactProof


theorem present_depth (t : DLDS.NaturalDeduction.Tree) (n : Nat) (hn : n ≤ t.height) : ∃ p : Ports t, depth t p=n := by
  induction t generalizing n with
  | hyp a => exact ⟨(),by simpa [DLDS.NaturalDeduction.Tree.height,depth,eq_comm] using hn⟩
  | intro a b t ih =>
    cases n with
    | zero => exact ⟨none,rfl⟩
    | succ n => obtain ⟨p,h⟩ := ih n (Nat.le_of_succ_le_succ hn); exact ⟨some p,congrArg Nat.succ h⟩
  | elim a b t u it iu =>
    cases n with
    | zero => exact ⟨none,rfl⟩
    | succ n =>
      have bound := Nat.le_of_succ_le_succ hn
      rcases le_max_iff.mp bound with l|r
      · obtain ⟨p,h⟩ := it n l
        exact ⟨some (.inl p),congrArg Nat.succ h⟩
      · obtain ⟨p,h⟩ := iu n r
        exact ⟨some (.inr p),congrArg Nat.succ h⟩


end DLDS.Size.CompactProof
