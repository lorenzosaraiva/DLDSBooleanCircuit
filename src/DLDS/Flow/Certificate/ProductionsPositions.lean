import DLDS.Flow.Certificate.Positions
import DLDS.Flow.Routes.Multiple.IntroductionModel


open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.Certificate
namespace DLDS.Search.AuthorizedPositions
abbrev Position := _root_.DLDS.Flow.Position


/-- Only certificate records and graph metadata are inspected. -/
def check (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate) :
    Position → Bool
  | .graphIdentity => decide (c.graph = d)
  | .rowKeyOrder => decide (c.rows.map Prod.fst = d.NODES)
  | .structuralDomain => _root_.DLDS.Flow.OnGraph.domainB d
  | .productionRow _ vertex =>
    decide
      (_root_.DLDS.Flow.Certificate.row c vertex =
       _root_.DLDS.Flow.Certificate.expectedRow k c vertex)
  | .rootDischarge _ vertex => _root_.DLDS.Flow.Positions.rootDischargeAtProfileB c vertex


end DLDS.Search.AuthorizedPositions
