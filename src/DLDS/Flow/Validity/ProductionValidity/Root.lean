import DLDS.Flow.Receiver.CombinedChecks.Views
import DLDS.Flow.Validity.Bridges.Derivability

 

open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.Flow.Semantic.BranchingGrid DLDS.Flow.Certificate
open DLDS.Flow.FlowBranchingGridBridge
namespace DLDS.Flow.ProductionValidity
theorem terminal_derivable (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph)
    (valid : DLDS.Flow.ValidWith productionList d)
    (v : Vertex) (listed : v ∈ d.NODES) (terminal : (Graph.neighborhood.outgoing v d).isEmpty=true) :
    DLDS.NaturalDeduction.Derives [] v.FORMULA := by
  obtain ⟨c,pass⟩ := (DLDS.Flow.views productionList d).1.mp valid
  exact DLDS.Compression.Output.checked_root_derives productionList d c pass v listed terminal

theorem terminal_marked_tree (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph)
    (valid : DLDS.Flow.ValidWith productionList d)
    (v : Vertex) (listed : v∈d.NODES) (terminal : (Graph.neighborhood.outgoing v d).isEmpty=true) :
    ∃ t : DLDS.NaturalDeduction.Tree, t.wellFormedB=true ∧ t.conclusion=v.FORMULA ∧ t.dependencies=[] ∧
      occurrenceMarkedB t.formulas v.FORMULA t.nodeCount (t.formulas.length+t.nodeCount)
        (encodeCertifiedNDTree t.formulas t (treeFormulaCoverage t))=true := by
  obtain ⟨t,wf,cl,eq⟩ := (_root_.DLDS.Flow.derivable_iff_valid_root _).mp (terminal_derivable productionList d valid v listed terminal)
  exact ⟨t,wf,eq,cl,eq ▸ occurrenceMarked_complete t.formulas t (treeFormulaCoverage t) wf cl⟩

theorem abstract_certificate (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) :
    DLDS.Flow.ValidWith productionList d ↔ ∃c,_root_.DLDS.Flow.Certificate.Accepted
      (DLDS.Flow.ProductionRows.kernel productionList) d c := by
  rw [(DLDS.Flow.views productionList d).1]
  exact exists_congr fun c => DLDS.Flow.Certificate.check_iff _ _ c

set_option cbv.warning false
end DLDS.Flow.ProductionValidity
