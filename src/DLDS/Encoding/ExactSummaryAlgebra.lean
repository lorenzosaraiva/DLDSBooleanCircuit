import DLDS.Flow.Routes.RouteFlow.Model

 

open DLDS.Flow.Routes

namespace DLDS.Flow.FaithfulKeyed

/-- The residual remains present even when its dependency union is empty. -/
def HasKey (xs : List _root_.DLDS.Flow.Routes.Route) (p : ColourPath) : Prop :=
  ∃ r ∈ xs, r.2 = p

def HasBit (xs : List _root_.DLDS.Flow.Routes.Route) (p : ColourPath) (f : Formula) : Prop :=
  ∃ r ∈ xs, r.2 = p ∧ f ∈ r.1

def SummaryEq (xs ys : List _root_.DLDS.Flow.Routes.Route) : Prop :=
  (∀ p, HasKey xs p ↔ HasKey ys p) ∧
  (∀ p f, HasBit xs p f ↔ HasBit ys p f)


theorem SummaryEq.symm {xs ys : List _root_.DLDS.Flow.Routes.Route} (h : SummaryEq xs ys) :
    SummaryEq ys xs := ⟨fun p => (h.1 p).symm, fun p f => (h.2 p f).symm⟩


theorem SummaryEq.of_mem_iff {xs ys : List _root_.DLDS.Flow.Routes.Route}
    (h : ∀ r, r ∈ xs ↔ r ∈ ys) : SummaryEq xs ys := by
  constructor
  · intro p
    simp only [HasKey, h]
  · intro p f
    simp only [HasBit, h]


@[simp] theorem mem_depRemove (f a : Formula) (xs : Dep) :
    f ∈ depRemove xs a ↔ f ∈ xs ∧ f ≠ a := by
  simp [depRemove, List.removeAll]


end DLDS.Flow.FaithfulKeyed
