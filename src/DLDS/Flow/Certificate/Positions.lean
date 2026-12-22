import DLDS.Flow.Certificate.RouteModel
import DLDS.Flow.Receiver.Composition


open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.Certificate

namespace DLDS.Flow.Positions

/-- The independent checks of a certificate: three on the graph and the list of rows, one production check for each listed vertex, and one closure check for each root. -/
inductive _root_.DLDS.Flow.Position where
  | graphIdentity
  | rowKeyOrder
  | structuralDomain
  | productionRow (slot : Nat) (node : Vertex)
  | rootDischarge (slot : Nat) (node : Vertex)
  deriving Repr, DecidableEq

/-- The complete nonempty and universal closure check for one stored profile. -/
def rootDischargeAtProfileB (c : _root_.DLDS.Flow.Certificate) (v : Vertex) : Bool :=
  !(_root_.DLDS.Flow.Certificate.row c v).isEmpty &&
    (_root_.DLDS.Flow.Certificate.row c v).all fun route => route.1.isEmpty && route.2.isEmpty

/-- Only certificate records and graph metadata are inspected. -/
def checkPositionProfileB (d : Graph) (c : _root_.DLDS.Flow.Certificate) :
    _root_.DLDS.Flow.Position → Bool
  | .graphIdentity => decide (c.graph = d)
  | .rowKeyOrder => decide (c.rows.map Prod.fst = d.NODES)
  | .structuralDomain => structuralValidB d
  | .productionRow _ vertex => decide (_root_.DLDS.Flow.Certificate.row c vertex = localExpectedProfile c vertex)
  | .rootDischarge _ vertex => rootDischargeAtProfileB c vertex


def FailedAtProfile (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (position : _root_.DLDS.Flow.Position) : Prop :=
  checkPositionProfileB d c position = false


theorem structuralValidB_complete (d : Graph)
    (valid : structuralValid d) : structuralValidB d = true := by
  classical
  simp only [structuralValidB, Bool.and_eq_true, List.all_eq_true]
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro edge member
    simpa using valid.1 edge member
  · intro edge member
    simpa using valid.2.1 edge member
  · intro v member
    by_cases incoming : Graph.neighborhood.incoming v d = []
    · simp [incoming]
    by_cases outgoing : Graph.neighborhood.outgoing v d = []
    · simp [outgoing]
    obtain elimination | introduction := valid.2.2 v member incoming outgoing
    · obtain ⟨hypothesis, predecessors, pairs⟩ := elimination
      have shape : nodeElimShapeWideB d v = true := by
        simp [nodeElimShapeWideB, hypothesis, predecessors, pairs]
      simp [shape]
    · obtain ⟨premise, alpha, beta, hypothesis, edge, formula,
        premiseFormula, pairs⟩ := introduction
      have shape : nodeIntroShapeB d v = true := by
        simp [nodeIntroShapeB, hypothesis, edge, formula, premiseFormula, pairs]
      simp [shape]


end DLDS.Flow.Positions
