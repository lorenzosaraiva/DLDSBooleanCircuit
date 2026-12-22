import DLDS.Flow.Certificate.CacheCorrectness
import DLDS.Flow.Routes.Lambda.FlowCache
import DLDS.Flow.Routes.Route.Reference

 

open DLDS.Flow.Semantic DLDS.Flow.Routes

namespace DLDS.Flow.Kernel

/-- A step that computes the routes of a vertex from the routes of the other vertices, with the proof that it depends only on the routes of the premises of the vertex. -/
structure _root_.DLDS.Flow.Kernel where
  step : Graph → (Vertex → List _root_.DLDS.Flow.Routes.Route) → Vertex → List _root_.DLDS.Flow.Routes.Route
  congr : ∀ d v left right,
    (∀ u ∈ predsOf d v, left u = right u) → step d left v = step d right v

/-- The routes of a vertex after iterating the step `fuel` times, starting from empty rows. -/
def evaluateAt (kernel : _root_.DLDS.Flow.Kernel) (d : Graph) : Nat → Vertex → List _root_.DLDS.Flow.Routes.Route
  | 0, _ => []
  | fuel + 1, v => kernel.step d (evaluateAt kernel d fuel) v

/-- The row of a vertex in a list of rows: the first entry for the vertex, or the empty row. -/
def lookup (rows : _root_.DLDS.Flow.Routes.Rows) (v : Vertex) : List _root_.DLDS.Flow.Routes.Route :=
  (_root_.DLDS.Flow.Routes.Rows.lookup? rows v).getD []

def specificationProductions (kernel : _root_.DLDS.Flow.Kernel) (d : Graph) (fuel : Nat) : _root_.DLDS.Flow.Routes.Rows :=
  d.NODES.map fun v => (v, evaluateAt kernel d fuel v)

def memoAt (kernel : _root_.DLDS.Flow.Kernel) (d : Graph) : Nat → _root_.DLDS.Flow.Routes.Rows
  | 0 => d.NODES.map fun v => (v, [])
  | fuel + 1 => d.NODES.map fun v => (v, kernel.step d (lookup (memoAt kernel d fuel)) v)

/-- Every vertex without consumers has a nonempty computed row in which every route is closed: no open hypothesis and no remaining path. -/
def _root_.DLDS.Flow.Kernel.rootsClosedB (kernel : _root_.DLDS.Flow.Kernel) (d : Graph) : Bool :=
  d.NODES.all fun v => !(Graph.neighborhood.outgoing v d).isEmpty ||
    (let routes := evaluateAt kernel d (stdFuel d) v
     !routes.isEmpty && routes.all fun route => route.1.isEmpty && route.2.isEmpty)


/-- Uses the guarded flow step for both label tests and the predecessor congruence proof for that step. -/
def tagged : _root_.DLDS.Flow.Kernel where
  step d := DLDS.Flow.LambdaFlow.stepWith d (DLDS.Flow.SingleIntroductionReference.Guarded.guard d) (DLDS.Flow.SingleIntroductionReference.Guarded.guard d)
  congr d v left right := DLDS.Flow.LambdaFlow.stepWith_congr_of_preds d
    (DLDS.Flow.SingleIntroductionReference.Guarded.guard d) (DLDS.Flow.SingleIntroductionReference.Guarded.guard d) v left right


theorem lookup_spec (kernel : _root_.DLDS.Flow.Kernel) (d : Graph) (fuel : Nat)
    {v : Vertex} (member : v ∈ d.NODES) :
    lookup (specificationProductions kernel d fuel) v = evaluateAt kernel d fuel v := by
  simp [lookup, specificationProductions,
    CacheCorrectness.flowProductionsLookup?_map_of_mem d.NODES _ member]


theorem rootsB_iff (kernel : _root_.DLDS.Flow.Kernel) (d : Graph) : _root_.DLDS.Flow.Kernel.rootsClosedB kernel d = true ↔
    ∀ root ∈ d.NODES, (Graph.neighborhood.outgoing root d).isEmpty = true →
      evaluateAt kernel d (stdFuel d) root ≠ [] ∧
      ∀ route ∈ evaluateAt kernel d (stdFuel d) root,
        route.1 = [] ∧ route.2 = [] := by
  simp only [_root_.DLDS.Flow.Kernel.rootsClosedB, List.all_eq_true, Bool.or_eq_true, Bool.and_eq_true,
    Bool.not_eq_true', List.isEmpty_eq_false_iff, List.isEmpty_iff]
  constructor
  · intro checked root member terminal
    exact (checked root member).resolve_left (by simp [terminal])
  · intro checked root member
    by_cases terminal : Graph.neighborhood.outgoing root d = []
    · exact Or.inr (checked root member terminal)
    · exact Or.inl (by simpa using terminal)

end DLDS.Flow.Kernel
