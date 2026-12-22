import DLDS.Flow.SeedFirst.Selection


open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.SeedFirstProduction

def NoDerived (p : DLDS.Flow.ProductionRows.Production) : Prop :=
  match p with | .hyp _ => True | .intro _ _ ss | .elim _ _ ss => ss = []
def Seedless (productionList : DLDS.Flow.ProductionRows.ProductionEntries) : Prop := ∀ e ∈ productionList, NoDerived e.2

theorem production_seedless (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex)
    (p : DLDS.Flow.ProductionRows.Production) (h : NoDerived p) :
    production prior v p = DLDS.Flow.ProductionFlow.step (DLDS.Flow.ProductionRows.spec p) prior v := by
  cases p with
  | hyp ss => rfl
  | intro a u ss =>
    change ss = [] at h
    subst ss
    simp [production,DLDS.Flow.ProductionFlow.step,DLDS.Flow.ProductionRows.spec,words,continuations]
    rfl
  | elim m n ss =>
    change ss = [] at h
    subst ss
    simp [production,DLDS.Flow.ProductionFlow.step,DLDS.Flow.ProductionRows.spec,words,continuations]
    rfl

theorem step_seedless (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (h : Seedless productionList) (d : Graph)
    (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex) : step productionList d prior v = DLDS.Flow.ProductionRows.step productionList d prior v := by
  unfold step DLDS.Flow.ProductionRows.step
  congr 1
  apply List.flatMap_congr
  rintro ⟨w,p⟩ he
  dsimp only
  split
  · simp only [contribution,DLDS.Flow.ProductionRows.contribution,production_seedless prior v p (h _ he)]
  · rfl

theorem kernel_seedless (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (h : Seedless productionList) :
    kernel productionList = DLDS.Flow.ProductionRows.kernel productionList := by
  have eq : (kernel productionList).step = (DLDS.Flow.ProductionRows.kernel productionList).step :=
    funext fun d => funext fun prior => funext fun v => step_seedless productionList h d prior v
  have ext : ∀ a b : _root_.DLDS.Flow.Kernel, a.step = b.step → a = b := by
    rintro ⟨a,ha⟩ ⟨b,hb⟩ e
    cases e
    rfl
  exact ext _ _ eq

theorem evaluate_seedless (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (h : Seedless productionList) (d : Graph) (n : Nat) (v : Vertex) :
    evaluate productionList d n v = DLDS.Flow.ProductionRows.evaluate productionList d n v := by rw [evaluate,kernel_seedless productionList h]


def _root_.DLDS.Flow.ProductionRows.authorizedEntries (d : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) : DLDS.Flow.ProductionRows.ProductionEntries :=
  productionList.filter fun e => DLDS.Flow.ProductionRows.authorizedB d e.1 e.2


end DLDS.Flow.SeedFirstProduction
