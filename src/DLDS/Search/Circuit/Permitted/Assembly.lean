import DLDS.Search.Circuit.Permitted.Production
import DLDS.Search.Circuit.Shared.Comparison
import DLDS.Search.Circuit.Shared.Plan

 

open DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Search.Circuit.Permitted
open Shared
set_option maxHeartbeats 20000000

def assembly {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (inputs : Vertex → List (RouteSlot n (1 + (F + I))))
    (v : Vertex) (code : Store) : Nat × Store :=
  let raw := routeSlots n (rawRouteSlots basis d productionList inputs v) code
  let produced := firstFlags n raw.1.length raw.1 raw.2
  let own := routeSlots n (inputs v) produced.2
  ordered n produced.1 own.1 own.2

theorem assembly_bounds {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (inputs : Vertex → List (RouteSlot n (1 + (F + I))))
    (v : Vertex) (code : Store) :
    Extends code (assembly basis d productionList inputs v code).2 ∧
      (assembly basis d productionList inputs v code).1 < n + (assembly basis d productionList inputs v code).2.size := by
  let raw := routeSlots n (rawRouteSlots basis d productionList inputs v) code
  let produced := firstFlags n raw.1.length raw.1 raw.2
  let own := routeSlots n (inputs v) produced.2
  obtain ⟨er,br,_⟩ := routeSlots_correct n (rawRouteSlots basis d productionList inputs v) code (by omega) (fun _ => false)
  obtain ⟨ep,bp,_⟩ := firstFlags_correct n raw.1.length raw.1 raw.2 (fun _ => false) br
  obtain ⟨eo,bo,_⟩ := routeSlots_correct n (inputs v) produced.2 (by omega) (fun _ => false)
  obtain ⟨ef,bf,_⟩ := ordered_correct n produced.1 own.1 own.2 (fun _ => false)
    (Bounded.weaken bp (Nat.add_le_add_left eo.size_le n)) bo
  exact ⟨((er.trans ep).trans eo).trans ef,bf⟩

theorem assembly_correct {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (inputs : Vertex → List (RouteSlot n (1 + (F + I))))
    (v : Vertex) (code : Store) (state : Bits) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (capacity : ([] :: graphWords d).length ≤ 2 ^ I) (supported : ∃ i, basis i = v.FORMULA)
    (inputCorrect : ∀ u, Encodes basis (graphWords d) state (inputs u) (prior u)) :
    let result := assembly basis d productionList inputs v code
    Extends code result.2 ∧ result.1 < n + result.2.size ∧
      memory n result.2 state result.1 = decide (prior v = DLDS.Flow.ProductionRows.step productionList d prior v) := by
  let raw := routeSlots n (rawRouteSlots basis d productionList inputs v) code
  let produced := firstFlags n raw.1.length raw.1 raw.2
  let own := routeSlots n (inputs v) produced.2
  have rawEnc := raw_correct basis d productionList inputs prior v state capacity supported inputCorrect
  have stableEnc := input_encodes basis (graphWords d) _ _ state code capacity rawEnc
  obtain ⟨er,br,rr⟩ := routeSlots_represents n basis (graphWords d) _ _ code (by omega) state stableEnc
  change Extends code raw.2 at er
  change Bounded raw.1 (n + raw.2.size) at br
  obtain ⟨ep,bp,_⟩ := firstFlags_correct n raw.1.length raw.1 raw.2 state br
  have rb := rr.encodes _ br capacity
  have de := rb.deduplicate capacity
  have selectedDedup := firstFlags_selected n raw.1 raw.2 state br
  have db := de.bits
  rw [firstOccurrences_correct,expressions_values _ _ _ br] at db
  have pr : Represents basis (graphWords d) (memory n produced.2 state) produced.1
      (DLDS.Flow.ProductionRows.step productionList d prior v) := ⟨de.fitting,selectedDedup.trans db⟩
  have ownEnc := input_encodes basis (graphWords d) _ _ state produced.2 capacity (inputCorrect v)
  obtain ⟨eo,bo,ro⟩ := routeSlots_represents n basis (graphWords d) _ _ produced.2 (by omega) state ownEnc
  have pc := pr.stable eo bp
  have pb := Bounded.weaken bp (Nat.add_le_add_left eo.size_le n)
  obtain ⟨ef,bf,vf⟩ := ordered_correct n produced.1 own.1 own.2 state pb bo
  refine ⟨((er.trans ep).trans eo).trans ef,bf,?_⟩
  change memory n (ordered n produced.1 own.1 own.2).2 state
    (ordered n produced.1 own.1 own.2).1 = _
  rw [vf,pc.bits,ro.bits]
  simp only [routeBits_map_equal_iff basis (graphWords d) _ _ pc.fitting ro.fitting capacity,eq_comm]

end DLDS.Search.Circuit.Permitted
