import DLDS.Size.Cost.CheckerDomain
import DLDS.Size.Cost.CombinedRoutesBounds

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost DLDS.Size.VerifyCost DLDS.Flow.Certificate DLDS.Size.CheckerCost
namespace DLDS.Flow.Costed

def checkerRun (priority : Bool) (p : DLDS.Package) : Bool × Nat :=
  let m := metadataRun p
  if m.1 then
    let d := domainRun p.graph
    if d.1 then
      let l := linesRun priority p
      if l.1 then
        let r := rootsRun p
        (r.1,24+m.2+d.2+l.2+r.2)
      else (false,24+m.2+d.2+l.2)
    else (false,16+m.2+d.2)
  else (false,8+m.2)


theorem checker_result (p : DLDS.Package) :
    (checkerRun false p).1 = DLDS.Flow.check p := by
  rw [checker_factorization]
  simp only [checkerRun,metadata_result,domain_result,lines_result,roots_result]
  split <;> simp_all
  split <;> simp_all
  split <;> simp_all

/-- Bounds the step count of the package checker by the checking budget evaluated at the package encoding cost. -/
theorem checker_bound (p : DLDS.Package) :
    (checkerRun false p).2 ≤ DLDS.Size.CheckerCost.checkerBudget (DLDS.Encoding.BitCost.Cost.package p) := by
  have mc := metadata_bound p
  have dc := (domain_bound p.graph).trans (domainBudget_mono (show DLDS.Encoding.BitCost.Cost.graph p.graph ≤ DLDS.Encoding.BitCost.Cost.package p by
    unfold DLDS.Encoding.BitCost.Cost.package; omega))
  have lc := lines_bound p
  have rc := roots_bound p
  dsimp only [checkerRun]; split
  · split
    · split <;> dsimp only <;> unfold checkerBudget <;> omega
    · unfold checkerBudget; omega
  · unfold checkerBudget; omega

/-- Policy-independent decoder/checker/terminal composition. Only the checker callback varies; decoder and terminal instrumentation are reused literally. -/
def receiveRun (run : DLDS.Package → Bool × Nat) (goal : Formula)
    (bits : Bits) : Bool × Nat :=
  let d := DLDS.Encoding.BitCost.Decode.decodeRun bits
  match d.1 with
  | none => (false,d.2+8)
  | some p =>
    let c := run p
    if c.1 then
      let t := terminalRun goal p.graph
      (t.1,d.2+c.2+t.2+16)
    else (false,d.2+c.2+16)


theorem receive_bound (run : DLDS.Package → Bool × Nat)
    (P : Nat → Nat) (mono : Monotone P)
    (bound : ∀ p, (run p).2 ≤ P (DLDS.Encoding.BitCost.Cost.package p)) (goal : Formula) (bits : Bits) :
    (receiveRun run goal bits).2 ≤ DLDS.Encoding.BitCost.Decode.polynomial (inputSize goal bits)+
      P (inputSize goal bits)+160*(inputSize goal bits)^3+16 := by
  have hd := DLDS.Encoding.BitCost.Decode.uniform_decoder bits
  have sz : bits.length ≤ inputSize goal bits := by unfold inputSize; omega
  have hp := DLDS.Encoding.BitCost.Decode.polynomial_mono sz
  cases h : (DLDS.Encoding.BitCost.Decode.decodeRun bits).1 with
  | none => simp only [receiveRun,h]; omega
  | some p =>
    have dec : package.decode bits = some p := (DLDS.Encoding.BitCost.Decode.decodeRun_result bits).symm.trans h
    have hs := DLDS.Encoding.BitCost.Decode.decoded_size bits p dec
    have hc := (bound p).trans (mono (hs.trans sz))
    have ht := decoded_terminal goal bits p dec
    simp only [receiveRun,h]
    split <;> dsimp only <;> omega

end DLDS.Flow.Costed

namespace DLDS.Flow

def verifyRun (goal : Formula) (bits : Bits) : Bool × Nat :=
  DLDS.Flow.Costed.receiveRun (DLDS.Flow.Costed.checkerRun false) goal bits

theorem verify_result (goal : Formula) (bits : Bits) :
    (verifyRun goal bits).1 = verifyGoal goal bits := by
  simp only [verifyRun,DLDS.Flow.Costed.receiveRun,DLDS.Encoding.BitCost.Decode.decodeRun_result,verifyGoal]
  cases h : package.decode bits with
  | none => simp [DLDS.Encoding.decode,h]
  | some p =>
    simp only [DLDS.Encoding.decode,h,checkGoal,DLDS.Flow.Costed.checker_result,terminal_result]
    cases hc : check p <;> simp [hc]

theorem verify_bound (goal : Formula) (bits : Bits) :
    (verifyRun goal bits).2 ≤
      DLDS.Encoding.BitCost.Decode.polynomial (DLDS.Size.VerifyCost.inputSize goal bits)+
      DLDS.Size.CheckerCost.checkerBudget (DLDS.Size.VerifyCost.inputSize goal bits)+
      160*(DLDS.Size.VerifyCost.inputSize goal bits)^3+16 :=
  DLDS.Flow.Costed.receive_bound (DLDS.Flow.Costed.checkerRun false) DLDS.Size.CheckerCost.checkerBudget
    DLDS.Size.CheckerCost.checkerBudget_mono DLDS.Flow.Costed.checker_bound goal bits


end DLDS.Flow

 

open DLDS.Encoding.BitCost
namespace DLDS.Flow

def receiverBudget (B : Nat) :=
  1024*B^10+3999776*B^9+48587264*B^8+260875792*B^7+
  807686666*B^6+1575543782*B^5+1980118800*B^4+
  1562946592*B^3+706860958*B^2+139908522*B+14272

theorem receiverBudget_eq (B : Nat) :
    receiverBudget B = DLDS.Encoding.BitCost.Decode.polynomial B+DLDS.Size.CheckerCost.checkerBudget B+160*B^3+16 := by
  rw [DLDS.Size.CheckerCost.checkerBudget_expanded]
  unfold receiverBudget DLDS.Encoding.BitCost.Decode.polynomial
  ring

theorem verify_polynomial (goal : Formula) (bits : Bits) :
    (verifyRun goal bits).1 = verifyGoal goal bits ∧
    (verifyRun goal bits).2 ≤ receiverBudget (1+bits.length+DLDS.Encoding.BitCost.Cost.formula goal) := by
  refine ⟨verify_result goal bits, ?_⟩
  rw [receiverBudget_eq]
  exact verify_bound goal bits

end DLDS.Flow
