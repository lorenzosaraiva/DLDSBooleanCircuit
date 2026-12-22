import DLDS.Flow.OccurrenceCover.Flow.Export
import DLDS.Flow.Grid.Support

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Certificate.Local DLDS.Flow.GridToken
namespace DLDS.Flow.ProductionGrid
open DLDS.Flow.OnGraph

/-- The grid step: decodes the tokens of the premises, applies the step of the table, and encodes the result. -/
def step (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (prior : (v : Vertex) → List (Token d v)) (v : Vertex) :
    List (Token d v) :=
  pack d v (DLDS.Flow.ProductionRows.step productionList d
    (fun u => project d u (prior u)) v)

/-- The tokens of a vertex after iterating the grid step `fuel` times. -/
def evaluateAt (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) : (fuel : Nat) → (v : Vertex) → List (Token d v)
  | 0, _ => []
  | fuel+1, v => step productionList d (evaluateAt productionList d fuel) v

/-- Every root cell is closed. -/
def acceptedB (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) : Bool :=
  d.NODES.all fun v => !(Graph.neighborhood.outgoing v d).isEmpty ||
    cellClosedB d v (evaluateAt productionList d (stdFuel d) v)

theorem representable (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (fuel : Nat) (v : Vertex)
    (route : _root_.DLDS.Flow.Routes.Route) (member : route ∈ DLDS.Flow.ProductionRows.evaluate productionList d fuel v) :
    decode d v (encode d v route) = route :=
  decode_encode d v route
    (DLDS.Flow.ProductionRows.evaluate_basis_represented productionList d fuel v route member).1
    (DLDS.Flow.ProductionRows.evaluate_basis_represented productionList d fuel v route member).2.1

theorem evaluateAt_setEq_routes (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) : ∀ fuel v,
    ListSetEq (project d v (evaluateAt productionList d fuel v)) (DLDS.Flow.ProductionRows.evaluate productionList d fuel v) := by
  intro fuel
  induction fuel with
  | zero => intro v; exact DLDS.Certificate.Local.ListSetEq.refl []
  | succ fuel ih =>
    intro v
    let produced := DLDS.Flow.ProductionRows.step productionList d
      (fun u => project d u (evaluateAt productionList d fuel u)) v
    have localEq : ListSetEq produced (DLDS.Flow.ProductionRows.evaluate productionList d (fuel+1) v) :=
      DLDS.Flow.ProductionRows.Export.step_prior_setEq productionList d _ _ ih v
    change ListSetEq (project d v (pack d v produced)) _
    exact (project_pack d v produced (fun route member =>
      representable productionList d (fuel+1) v route ((localEq route).mp member))).trans localEq


theorem cellClosed_evaluate_eq (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (fuel : Nat) (v : Vertex) :
    cellClosedB d v (evaluateAt productionList d fuel v) =
      (!(DLDS.Flow.ProductionRows.evaluate productionList d fuel v).isEmpty &&
        (DLDS.Flow.ProductionRows.evaluate productionList d fuel v).all fun route => route.1.isEmpty && route.2.isEmpty) := by
  apply Bool.eq_iff_iff.mpr
  rw [cellClosed_iff, ← DLDS.Flow.FaithfulKeyed.closedRoutes_iff_bool]
  exact (DLDS.Flow.FaithfulKeyed.SummaryEq.of_mem_iff (evaluateAt_setEq_routes productionList d fuel v)).closed_iff

theorem acceptedB_eq_rootsB (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) :
    acceptedB productionList d = _root_.DLDS.Flow.Kernel.rootsClosedB (DLDS.Flow.ProductionRows.kernel productionList) d := by
  simp only [acceptedB, _root_.DLDS.Flow.Kernel.rootsClosedB, cellClosed_evaluate_eq]


end DLDS.Flow.ProductionGrid
