import DLDS.Flow.Certificate.Kernel


open DLDS.Flow.Semantic DLDS.Flow.Routes

namespace DLDS.Flow.Certificate

/-- A certificate: a graph and a stored row of routes for each vertex. -/
structure _root_.DLDS.Flow.Certificate where
  graph : Graph
  rows : _root_.DLDS.Flow.Routes.Rows
  deriving Repr

/-- The stored row of a vertex. -/
abbrev _root_.DLDS.Flow.Certificate.row (c : _root_.DLDS.Flow.Certificate) : Vertex → List _root_.DLDS.Flow.Routes.Route := DLDS.Flow.Kernel.lookup c.rows

/-- The row that the step computes at a vertex from the stored rows of its premises. -/
def _root_.DLDS.Flow.Certificate.expectedRow (kernel : _root_.DLDS.Flow.Kernel) (c : _root_.DLDS.Flow.Certificate)
    (v : Vertex) : List _root_.DLDS.Flow.Routes.Route := kernel.step c.graph (_root_.DLDS.Flow.Certificate.row c) v

abbrev localExpectedProfile := _root_.DLDS.Flow.Certificate.expectedRow DLDS.Flow.Kernel.tagged

/-- The certificate is for the given graph and lists exactly its vertices, in order. -/
def _root_.DLDS.Flow.Certificate.Formed (d : Graph) (c : _root_.DLDS.Flow.Certificate) : Prop :=
  c.graph = d ∧ c.rows.map Prod.fst = d.NODES


/-- Every vertex without consumers has a nonempty stored row in which every route is closed. -/
def _root_.DLDS.Flow.Certificate.RootsClosed (d : Graph) (c : _root_.DLDS.Flow.Certificate) : Prop :=
  ∀ root ∈ d.NODES, (Graph.neighborhood.outgoing root d).isEmpty = true →
    _root_.DLDS.Flow.Certificate.row c root ≠ [] ∧ ∀ route ∈ _root_.DLDS.Flow.Certificate.row c root, route.1 = [] ∧ route.2 = []


def _root_.DLDS.Flow.Certificate.formedB (d : Graph) (c : _root_.DLDS.Flow.Certificate) : Bool :=
  decide (c.graph = d) && decide (c.rows.map Prod.fst = d.NODES)


/-- At each vertex without an outgoing deduction, checks that the stored row is nonempty and that every route has empty dependencies and an empty word. -/
def _root_.DLDS.Flow.Certificate.rootsClosedB (d : Graph) (c : _root_.DLDS.Flow.Certificate) : Bool :=
  d.NODES.all fun v => !(Graph.neighborhood.outgoing v d).isEmpty ||
    (let routes := _root_.DLDS.Flow.Certificate.row c v
     !routes.isEmpty && routes.all fun route => route.1.isEmpty && route.2.isEmpty)


def generateFor (kernel : _root_.DLDS.Flow.Kernel) (d : Graph) : _root_.DLDS.Flow.Certificate :=
  ⟨d, DLDS.Flow.Kernel.memoAt kernel d (stdFuel d)⟩


theorem expandedCompleteProfileB_iff (d : Graph) (c : _root_.DLDS.Flow.Certificate) :
    _root_.DLDS.Flow.Certificate.formedB d c = true ↔ _root_.DLDS.Flow.Certificate.Formed d c := by
  simp [_root_.DLDS.Flow.Certificate.formedB, _root_.DLDS.Flow.Certificate.Formed]


theorem universalRootDischargeProfileB_iff (d : Graph) (c : _root_.DLDS.Flow.Certificate) :
    _root_.DLDS.Flow.Certificate.rootsClosedB d c = true ↔ _root_.DLDS.Flow.Certificate.RootsClosed d c := by
  simp only [_root_.DLDS.Flow.Certificate.rootsClosedB, _root_.DLDS.Flow.Certificate.RootsClosed, List.all_eq_true,
    Bool.or_eq_true, Bool.and_eq_true, Bool.not_eq_true',
    List.isEmpty_eq_false_iff, List.isEmpty_iff]
  constructor
  · intro checked root member terminal
    exact (checked root member).resolve_left (by simp [terminal])
  · intro checked root member
    by_cases terminal : Graph.neighborhood.outgoing root d = []
    · exact Or.inr (checked root member terminal)
    · exact Or.inl (by simpa using terminal)


end DLDS.Flow.Certificate
