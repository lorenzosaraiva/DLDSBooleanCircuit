import DLDS.Flow.Certificate.Positions
import DLDS.Flow.Routes.Multiple.IntroductionModel


open DLDS.Flow.Semantic DLDS.Flow.Routes
namespace DLDS.Flow.OnGraph
set_option maxHeartbeats 2000000


theorem shape_has_incoming (d : Graph) (v : Vertex)
    (shape : multiIntroShapeB d v = true) : Graph.neighborhood.incoming v d ≠ [] := by
  cases formula : v.FORMULA with
  | atom symbol => simp [multiIntroShapeB, formula] at shape
  | implication alpha beta =>
    have parts : v.HYPOTHESIS = false ∧
        (((elimPairsAt d v).isEmpty = true ∧ 2 ≤ (Graph.neighborhood.incoming v d).length) ∧
          (Graph.neighborhood.incoming v d).all (fun e => e.START.FORMULA == beta) = true) := by
      simpa only [multiIntroShapeB, formula, Bool.and_eq_true, Bool.not_eq_true',
        decide_eq_true_eq] using shape
    have length := parts.2.1.2
    intro empty
    simp [empty] at length


end DLDS.Flow.OnGraph
