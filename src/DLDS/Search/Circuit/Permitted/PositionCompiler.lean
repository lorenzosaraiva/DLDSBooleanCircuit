import DLDS.Flow.Certificate.ProductionsPositions
import DLDS.Search.Circuit.Permitted.Assembly
import DLDS.Search.Circuit.Permitted.Components
import DLDS.Search.Circuit.Permitted.Inputs

 

open DLDS.Flow.Routes DLDS.Flow.Certificate
namespace DLDS.Search.Circuit.Permitted
open Shared

def productionComponent {n F I : Nat} (basis : Fin F → Formula) (graph : Graph)
    (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (inputs : Vertex → List (RouteSlot n (1+(F+I))))
    (v : Vertex) : Component n :=
  ⟨assembly basis graph productionList inputs v,fun code => assembly_bounds basis graph productionList inputs v code⟩

def positionComponent {n F I : Nat} (basis : Fin F → Formula) (graph metadata : Graph)
    (keys : List Vertex) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) : DLDS.Search.AuthorizedPositions.Position → Component n
  | .graphIdentity => .ofExpr (.constant (decide (metadata = graph)))
  | .rowKeyOrder => .ofExpr (.constant (decide (keys = graph.NODES)))
  | .structuralDomain => .ofExpr (.constant (_root_.DLDS.Flow.OnGraph.domainB graph))
  | .productionRow _ v => productionComponent basis metadata productionList inputs v
  | .rootDischarge _ v => .ofExpr (rootExpr (inputs v))

theorem positionComponent_correct {n F I : Nat} (basis : Fin F → Formula)
    (graph metadata : Graph) (keys : List Vertex) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (c : _root_.DLDS.Flow.Certificate) (state : Bits)
    (sameGraph : c.graph = metadata) (sameKeys : c.rows.map Prod.fst = keys)
    (capacity : ([]::graphWords metadata).length ≤ 2^I)
    (encoded : ∀ v, Encodes basis (graphWords metadata) state (inputs v) (_root_.DLDS.Flow.Certificate.row c v))
    (position : DLDS.Search.AuthorizedPositions.Position)
    (supported : ∀ slot v, position = .productionRow slot v → ∃ i, basis i = v.FORMULA) :
    (positionComponent basis graph metadata keys productionList inputs position).Correct state
      (DLDS.Search.AuthorizedPositions.check (DLDS.Flow.ProductionRows.kernel productionList) graph c position) := by
  cases position with
  | graphIdentity =>
    simpa [positionComponent,DLDS.Search.AuthorizedPositions.check,sameGraph] using
      DLDS.Search.Circuit.Permitted.Component.ofExpr_correct (n := n) (.constant (decide (metadata=graph))) state
  | rowKeyOrder =>
    simpa [positionComponent,DLDS.Search.AuthorizedPositions.check,sameKeys] using
      DLDS.Search.Circuit.Permitted.Component.ofExpr_correct (n := n) (.constant (decide (keys=graph.NODES))) state
  | structuralDomain => exact DLDS.Search.Circuit.Permitted.Component.ofExpr_correct _ state
  | rootDischarge slot v =>
    have h := DLDS.Search.Circuit.Permitted.Component.ofExpr_correct (rootExpr (inputs v)) state
    rw [rootExpr_correct basis _ _ _ state (encoded v) capacity] at h
    exact h
  | productionRow slot v =>
    intro code
    have h := assembly_correct basis metadata productionList inputs v code state (_root_.DLDS.Flow.Certificate.row c) capacity
      (supported slot v rfl) encoded
    simpa [positionComponent,productionComponent,DLDS.Search.AuthorizedPositions.check,_root_.DLDS.Flow.Certificate.expectedRow,
      DLDS.Flow.ProductionRows.kernel,sameGraph] using h.2.2

end DLDS.Search.Circuit.Permitted
