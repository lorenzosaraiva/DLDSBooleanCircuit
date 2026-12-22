import DLDS.Compression.Driver.ClosedAcceptance

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
open DLDS.Flow.ProductionFlow DLDS.Flow.Certificate DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
namespace DLDS.Size.CrossCertificate


def depth : (t : DLDS.NaturalDeduction.Tree) → Ports t → Nat
  | .hyp _, _ => 0
  | .intro _ _ _, none => 0
  | .intro _ _ t, some p => depth t p + 1
  | .elim _ _ _ _, none => 0
  | .elim _ _ t _, some (.inl p) => depth t p + 1
  | .elim _ _ _ u, some (.inr p) => depth u p + 1

theorem placement_depth (t : DLDS.NaturalDeduction.Tree) (base next : Nat) (p : Ports t) :
    (placement t base next p).LEVEL = base + depth t p := by
  induction t generalizing base next with
  | hyp a => rfl
  | intro a b t ih =>
    cases p with
    | none => rfl
    | some p => simp only [placement,depth,ih]; omega
  | elim a b t u iht ihu =>
    cases p with
    | none => rfl
    | some p =>
      cases p with
      | inl p => simp only [placement,depth,iht]; omega
      | inr p => simp only [placement,depth,ihu]; omega


end DLDS.Size.CrossCertificate
