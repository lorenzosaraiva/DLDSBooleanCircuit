import DLDS.Compression.Export.CompactLiteral


open DLDS.Flow.Semantic DLDS.Encoding.BitCost
namespace DLDS.Flow.Compact

def sizeCoefficient (k : Nat) := 8123488+154914072*k^1+1361475938*k^2+7274161742*k^3+26287139968*k^4+67679316968*k^5+127395951648*k^6+177034661248*k^7+181055752704*k^8+134078478336*k^9+69527462400*k^10+23733596160*k^11+4725319680*k^12+406093824*k^13
def sizeConstant (k : Nat) := 16349276+310749922*k^1+2726317590*k^2+14555015536*k^3+52582086280*k^4+135363882304*k^5+254793724608*k^6+354069557504*k^7+362111505408*k^8+268156956672*k^9+139054924800*k^10+47467192320*k^11+9450639360*k^12+812187648*k^13

theorem budget_affine (k A : Nat) : literalBudget k A = sizeCoefficient k*A+sizeConstant k := by
  simp only [literalBudget,graphBudget,entryCount,lineBudget,routeBudget,nodeBudget,heightBudget,formulaBudget,colourBudget,dependencyBudget,wordBudget,edgeBudget,ancestorBudget,useBudget,seedBudget,entryBudget,vertexBudget,DLDS.Compression.CoherentQuotient.familyF,sizeCoefficient,sizeConstant]
  ring

theorem coefficient_bound (k : Nat) : sizeCoefficient k+sizeConstant k ≤ 2462193537404*(k+1)^13 := by
  have p0 : k^0 ≤ (k+1)^13 := (Nat.pow_le_pow_left (Nat.le_succ k) 0).trans (Nat.pow_le_pow_right (by omega) (by omega : 0 ≤ 13))
  have p1 : k^1 ≤ (k+1)^13 := (Nat.pow_le_pow_left (Nat.le_succ k) 1).trans (Nat.pow_le_pow_right (by omega) (by omega : 1 ≤ 13))
  have p2 : k^2 ≤ (k+1)^13 := (Nat.pow_le_pow_left (Nat.le_succ k) 2).trans (Nat.pow_le_pow_right (by omega) (by omega : 2 ≤ 13))
  have p3 : k^3 ≤ (k+1)^13 := (Nat.pow_le_pow_left (Nat.le_succ k) 3).trans (Nat.pow_le_pow_right (by omega) (by omega : 3 ≤ 13))
  have p4 : k^4 ≤ (k+1)^13 := (Nat.pow_le_pow_left (Nat.le_succ k) 4).trans (Nat.pow_le_pow_right (by omega) (by omega : 4 ≤ 13))
  have p5 : k^5 ≤ (k+1)^13 := (Nat.pow_le_pow_left (Nat.le_succ k) 5).trans (Nat.pow_le_pow_right (by omega) (by omega : 5 ≤ 13))
  have p6 : k^6 ≤ (k+1)^13 := (Nat.pow_le_pow_left (Nat.le_succ k) 6).trans (Nat.pow_le_pow_right (by omega) (by omega : 6 ≤ 13))
  have p7 : k^7 ≤ (k+1)^13 := (Nat.pow_le_pow_left (Nat.le_succ k) 7).trans (Nat.pow_le_pow_right (by omega) (by omega : 7 ≤ 13))
  have p8 : k^8 ≤ (k+1)^13 := (Nat.pow_le_pow_left (Nat.le_succ k) 8).trans (Nat.pow_le_pow_right (by omega) (by omega : 8 ≤ 13))
  have p9 : k^9 ≤ (k+1)^13 := (Nat.pow_le_pow_left (Nat.le_succ k) 9).trans (Nat.pow_le_pow_right (by omega) (by omega : 9 ≤ 13))
  have p10 : k^10 ≤ (k+1)^13 := (Nat.pow_le_pow_left (Nat.le_succ k) 10).trans (Nat.pow_le_pow_right (by omega) (by omega : 10 ≤ 13))
  have p11 : k^11 ≤ (k+1)^13 := (Nat.pow_le_pow_left (Nat.le_succ k) 11).trans (Nat.pow_le_pow_right (by omega) (by omega : 11 ≤ 13))
  have p12 : k^12 ≤ (k+1)^13 := (Nat.pow_le_pow_left (Nat.le_succ k) 12).trans (Nat.pow_le_pow_right (by omega) (by omega : 12 ≤ 13))
  have p13 : k^13 ≤ (k+1)^13 := (Nat.pow_le_pow_left (Nat.le_succ k) 13).trans (Nat.pow_le_pow_right (by omega) (by omega : 13 ≤ 13))
  simp only [pow_zero] at p0
  unfold sizeCoefficient sizeConstant
  omega

theorem budget_bound (k A : Nat) : literalBudget k A ≤ 2462193537404*(k+1)^13*(A+1) := by
  rw [budget_affine]
  calc
    _ ≤ (sizeCoefficient k+sizeConstant k)*(A+1) := by nlinarith
    _ ≤ _ := Nat.mul_le_mul_right _ (coefficient_bound k)

theorem literal_parameter_bound (k : Nat) :
    literalSize k ≤ 2462193537404*(k+1)^13*(ancestryCount k+1) :=
  (literal_bound k).trans (budget_bound k _)


end DLDS.Flow.Compact
