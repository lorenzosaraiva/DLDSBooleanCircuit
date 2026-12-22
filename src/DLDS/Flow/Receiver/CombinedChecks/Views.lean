import DLDS.Flow.Receiver.CombinedRoutesVerification
import DLDS.Flow.Grid.ProductionGrid



open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ReadingTrees
namespace DLDS.Flow

namespace Flow

/-- Flow: validity of a graph together with a table of rule applications. -/
abbrev _root_.DLDS.Flow.ValidWith (productionList : _root_.DLDS.Flow.ProductionList) := _root_.DLDS.Flow.Kernel.Valid (DLDS.Flow.ProductionRows.kernel productionList)
/-- Well-formedness of the graph, as used in the statements. -/
abbrev _root_.DLDS.Flow.Domain := _root_.DLDS.Flow.WellFormed
end Flow

namespace Grid
abbrev acceptedB := DLDS.Flow.ProductionGrid.acceptedB

theorem valid_iff (productionList : _root_.DLDS.Flow.ProductionList) (graph : Graph) : DLDS.Flow.ValidWith productionList graph ↔
    DLDS.Flow.Domain graph ∧ _root_.DLDS.Flow.UnitLevels graph ∧ acceptedB productionList graph = true := by
  change DLDS.Flow.ValidWith productionList graph ↔ DLDS.Flow.Domain graph ∧ _root_.DLDS.Flow.UnitLevels graph ∧
    DLDS.Flow.ProductionGrid.acceptedB productionList graph = true
  rw [DLDS.Flow.ProductionGrid.acceptedB_eq_rootsB]
  rfl
end Grid

namespace Readings
abbrev Payload := _root_.DLDS.Flow.ProductionReadings.Yields
abbrev verdict := DLDS.Flow.ProductionReadings.verdict

/-- For a listed vertex in the domain, a route has a reading occurrence there exactly when it belongs to evaluation at the graph’s standard fuel. -/
theorem occurrence_iff (productionList : _root_.DLDS.Flow.ProductionList) (graph : Graph) (domain : DLDS.Flow.Domain graph)
    (v : Vertex) (listed : v ∈ graph.NODES) (r : _root_.DLDS.Flow.Routes.Route) :
    (∃ key, vertex key = v ∧ Payload productionList graph key r) ↔
      r ∈ _root_.DLDS.Compression.Output.evaluate productionList graph (stdFuel graph) v := by
  constructor
  · rintro ⟨key,place,reading⟩
    obtain ⟨fuel,eventually⟩ := DLDS.Flow.ProductionReadings.payload_eventually reading
    have member := eventually (max fuel (stdFuel graph)) (Nat.le_max_left _ _)
    rw [place] at member
    have stable : DLDS.Flow.ProductionRows.evaluate productionList graph (max fuel (stdFuel graph)) v =
        DLDS.Flow.ProductionRows.evaluate productionList graph (stdFuel graph) v :=
      DLDS.Compression.Output.standard productionList graph domain v listed _ (Nat.le_max_right _ _)
    rw [stable] at member
    exact member
  · exact DLDS.Flow.ProductionReadings.evaluateAt_payload productionList graph (stdFuel graph) v r

theorem valid_iff (productionList : _root_.DLDS.Flow.ProductionList) (graph : Graph) : DLDS.Flow.ValidWith productionList graph ↔
    DLDS.Flow.Domain graph ∧ _root_.DLDS.Flow.UnitLevels graph ∧ verdict productionList graph := by
  constructor
  · intro valid
    refine ⟨valid.1,valid.2.1,?_,?_⟩
    · intro v listed terminal
      obtain ⟨r,member⟩ := List.exists_mem_of_ne_nil _
        ((DLDS.Flow.Kernel.rootsB_iff _ _).mp valid.2.2 v listed terminal).1
      obtain ⟨key,place,reading⟩ := (occurrence_iff productionList graph valid.1 v listed r).mpr member
      exact ⟨key,place,r,reading⟩
    · intro v listed terminal key r place reading
      exact ((DLDS.Flow.Kernel.rootsB_iff _ _).mp valid.2.2 v listed terminal).2 r
        ((occurrence_iff productionList graph valid.1 v listed r).mp ⟨key,place,reading⟩)
  · rintro ⟨domain,levels,live,closed⟩
    refine ⟨domain,levels,(DLDS.Flow.Kernel.rootsB_iff _ _).mpr ?_⟩
    intro v listed terminal
    obtain ⟨key,place,r,reading⟩ := live v listed terminal
    have member := (occurrence_iff productionList graph domain v listed r).mp ⟨key,place,reading⟩
    refine ⟨?_,?_⟩
    · exact List.ne_nil_of_mem member
    · intro q present
      obtain ⟨key,place,reading⟩ := (occurrence_iff productionList graph domain v listed q).mpr present
      exact closed v listed terminal key q place reading
end Readings

theorem views (productionList : _root_.DLDS.Flow.ProductionList) (graph : Graph) :
    (DLDS.Flow.ValidWith productionList graph ↔ ∃ c, check ⟨graph,productionList,c⟩ = true) ∧
    (DLDS.Flow.ValidWith productionList graph ↔ DLDS.Flow.Domain graph ∧ _root_.DLDS.Flow.UnitLevels graph ∧
      DLDS.Flow.Grid.acceptedB productionList graph = true) ∧
    (DLDS.Flow.ValidWith productionList graph ↔ DLDS.Flow.Domain graph ∧ _root_.DLDS.Flow.UnitLevels graph ∧
      DLDS.Flow.Readings.verdict productionList graph) :=
  ⟨DLDS.Flow.Certificate.valid_iff_exists_checked _ _,
    DLDS.Flow.Grid.valid_iff productionList graph, DLDS.Flow.Readings.valid_iff productionList graph⟩


end DLDS.Flow
