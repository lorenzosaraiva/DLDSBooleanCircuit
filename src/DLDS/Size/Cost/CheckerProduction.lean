import DLDS.Flow.SeedFirst.Selection
import DLDS.Size.Cost.CheckerCross
import DLDS.Size.Cost.CheckerPayload

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost DLDS.Size.VerifyCost
namespace DLDS.Size.CheckerCost

/-- Returns the selected continuation words and the cost of selecting them. With zero inputs and an empty tail it reads the seed words and retains the tail exactly when the priority condition does not suppress it. -/
def wordsRun (originalEmpty zeroInputs : Bool) (tail : ColourPath) (seeds : List (Seed Vertex)) :
    List ColourPath × Nat :=
  if originalEmpty && zeroInputs && tail.isEmpty && !seeds.isEmpty then
    let s := mapRun (fun x : Seed Vertex => (x.word,8)) seeds
    (s.1,32+s.2)
  else if zeroInputs && tail.isEmpty then
    let s := mapRun (fun x : Seed Vertex => (x.word,8)) seeds
    (tail::s.1,32+s.2)
  else ([tail],32)

theorem words_result (e z : Bool) (w : ColourPath) (ss : List (Seed Vertex)) :
    (wordsRun e z w ss).1 = DLDS.Flow.SeedFirstProduction.words e z w ss := by
  simp only [wordsRun,DLDS.Flow.SeedFirstProduction.words,continuations]
  split <;> simp [map_result]
  split <;> simp [map_result]

theorem words_bound (e z : Bool) (w : ColourPath) (ss : List (Seed Vertex)) :
    (wordsRun e z w ss).2 ≤ 64*(ss.length+1) := by
  have h := map_bound (fun x : Seed Vertex => (x.word,8)) ss 8 (by simp)
  unfold wordsRun; split <;> dsimp only
  · omega
  · split <;> dsimp only <;> omega


def trialBudget (K : Nat) :=
  512*(K+1)+2*crossBudget K+K*(64*K+16)+normalBudget (6*K+3)


def productionBudget (K L : Nat) :=
  128*(K+1)+normalBudget (6*K+3)+L+
  K*(trialBudget K+8*(K+1)+8)+
  K*(16+L+K*(trialBudget K+8*(K+1)+8)+8*(K*(K+1))+8)+32


end DLDS.Size.CheckerCost
