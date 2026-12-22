import DLDS.Encoding.DecodePackage

 

section
namespace DLDS.Encoding.BitCost.Decode

def polynomial (N : Nat) : Nat :=
  16*N^7 + 266*N^6 + 3406*N^5 + 25840*N^4 + 90296*N^3 + 127158*N^2 + 73226*N + 13904

def natB (N : Nat) := 16*(N+1)^2
def pairB (x y : Nat) := x+y+8
def recordB (x : Nat) := x+16+8
def listB (N x : Nat) := natB N+(N+1)*(x+8+2*(N+1))+8
def charB (N : Nat) := natB N+(256+8*(N+1))+8
def stringB (N : Nat) := listB N (charB N)+(8+1280*N)+8
def formulaB (N : Nat) := 16*(N+1)^2+(N+1)*(stringB N+8+2*(N+1))+8
def vertexB (N : Nat) := recordB (pairB (natB N) (pairB (natB N) (pairB (formulaB N) (pairB 8 (pairB 8 (listB N (natB N)))))))
def deductionB (N : Nat) := recordB (pairB (vertexB N) (pairB (vertexB N) (pairB (natB N) (listB N (formulaB N)))))
def ancestorB (N : Nat) := recordB (pairB (vertexB N) (pairB (vertexB N) (listB N (natB N))))
def graphB (N : Nat) := recordB (pairB (listB N (vertexB N)) (pairB (listB N (deductionB N)) (listB N (ancestorB N))))
def useB (N : Nat) := recordB (pairB (vertexB N) (pairB (natB N) (listB N (formulaB N))))
def seedB (N : Nat) := recordB (pairB 8 (pairB (vertexB N) (listB N (natB N))))
def ruleB (N : Nat) := recordB (pairB (listB N (seedB N)) (pairB (pairB (formulaB N) (pairB (useB N) (listB N (seedB N)))) (pairB (useB N) (pairB (useB N) (listB N (seedB N))))))
def entryB (N : Nat) := pairB (vertexB N) (ruleB N)
def productionListB (N : Nat) := listB N (entryB N)
def routeB (N : Nat) := pairB (listB N (formulaB N)) (listB N (natB N))
def rowB (N : Nat) := pairB (vertexB N) (listB N (routeB N))
def certificateB (N : Nat) := recordB (pairB (graphB N) (listB N (rowB N)))
def packageB (N : Nat) := recordB (pairB (graphB N) (pairB (productionListB N) (certificateB N)))

theorem character_budget (N : Nat) : characterMeter.budget N = charB N := by
  rfl

theorem string_budget (N : Nat) : stringMeter.budget N = stringB N := by
  change listB N (characterMeter.budget N)+(8+1280*N)+8 = stringB N
  rw [character_budget]
  rfl

theorem formula_budget (N : Nat) : formulaMeter.budget N = formulaB N := by
  change 16*(N+1)^2+(N+1)*(stringMeter.budget N+8+2*(N+1))+8 = formulaB N
  rw [string_budget]
  rfl

theorem vertex_budget (N : Nat) : vertexMeter.budget N = vertexB N := by
  change recordB (pairB (natB N) (pairB (natB N) (pairB (formulaMeter.budget N) (pairB 8 (pairB 8 (listB N (natB N))))))) = vertexB N
  rw [formula_budget]
  rfl

theorem deduction_budget (N : Nat) : deductionMeter.budget N = deductionB N := by
  change recordB (pairB (vertexMeter.budget N) (pairB (vertexMeter.budget N) (pairB (natB N) (listB N (formulaMeter.budget N))))) = deductionB N
  rw [formula_budget,vertex_budget]
  rfl

theorem ancestor_budget (N : Nat) : ancestorMeter.budget N = ancestorB N := by
  change recordB (pairB (vertexMeter.budget N) (pairB (vertexMeter.budget N) (listB N (natB N)))) = ancestorB N
  rw [vertex_budget]
  rfl

theorem graph_budget (N : Nat) : graphMeter.budget N = graphB N := by
  change recordB (pairB (listB N (vertexMeter.budget N)) (pairB (listB N (deductionMeter.budget N)) (listB N (ancestorMeter.budget N)))) = graphB N
  rw [vertex_budget,deduction_budget,ancestor_budget]
  rfl

theorem use_budget (N : Nat) : useMeter.budget N = useB N := by
  change recordB (pairB (vertexMeter.budget N) (pairB (natB N) (listB N (formulaMeter.budget N)))) = useB N
  rw [formula_budget,vertex_budget]
  rfl

theorem seed_budget (N : Nat) : seedMeter.budget N = seedB N := by
  change recordB (pairB 8 (pairB (vertexMeter.budget N) (listB N (natB N)))) = seedB N
  rw [vertex_budget]
  rfl

theorem rule_budget (N : Nat) : ruleMeter.budget N = ruleB N := by
  change recordB (pairB (listB N (seedMeter.budget N)) (pairB (pairB (formulaMeter.budget N) (pairB (useMeter.budget N) (listB N (seedMeter.budget N)))) (pairB (useMeter.budget N) (pairB (useMeter.budget N) (listB N (seedMeter.budget N)))))) = ruleB N
  rw [formula_budget,use_budget,seed_budget]
  rfl

theorem entry_budget (N : Nat) : entryMeter.budget N = entryB N := by
  change pairB (vertexMeter.budget N) (ruleMeter.budget N) = entryB N
  rw [vertex_budget,rule_budget]
  rfl

theorem productionList_budget (N : Nat) : productionListMeter.budget N = productionListB N := by
  change listB N (entryMeter.budget N) = productionListB N
  rw [entry_budget]
  rfl

theorem route_budget (N : Nat) : routeMeter.budget N = routeB N := by
  change pairB (listB N (formulaMeter.budget N)) (listB N (natB N)) = routeB N
  rw [formula_budget]
  rfl

theorem row_budget (N : Nat) : rowMeter.budget N = rowB N := by
  change pairB (vertexMeter.budget N) (listB N (routeMeter.budget N)) = rowB N
  rw [vertex_budget,route_budget]
  rfl

theorem certificate_budget (N : Nat) : certificateMeter.budget N = certificateB N := by
  change recordB (pairB (graphMeter.budget N) (listB N (rowMeter.budget N))) = certificateB N
  rw [graph_budget,row_budget]
  rfl

theorem package_budget (N : Nat) : packageMeter.budget N = packageB N := by
  change recordB (pairB (graphMeter.budget N) (pairB (productionListMeter.budget N) (certificateMeter.budget N))) = packageB N
  rw [graph_budget,productionList_budget,certificate_budget]
  rfl


theorem decoderBudget_eq (N : Nat) : decoderBudget N = polynomial N := by
  rw [decoderBudget,_root_.DLDS.Encoding.BitCost.Decode.package_budget]
  unfold packageB certificateB rowB routeB productionListB entryB ruleB seedB useB graphB
    ancestorB deductionB vertexB formulaB stringB charB listB pairB recordB natB polynomial
  ring

theorem uniform_decoder (bs : Bits) : (decodeRun bs).2 ≤ polynomial bs.length := by
  rw [← decoderBudget_eq]
  exact decodeRun_bound bs

theorem polynomial_mono {n m : Nat} (h : n ≤ m) : polynomial n ≤ polynomial m := by
  unfold polynomial
  gcongr


end DLDS.Encoding.BitCost.Decode

end
section
open DLDS.Flow.Semantic
namespace DLDS.Encoding.BitCost.Decode


theorem numeral_positive (n : Nat) : 1 ≤ DLDS.Encoding.BitCost.Cost.numeral n := by unfold DLDS.Encoding.BitCost.Cost.numeral; omega


end DLDS.Encoding.BitCost.Decode

end
