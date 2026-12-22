import DLDS.Flow.Routes.Multiple.IntroductionIncludeTerminal
import DLDS.Flow.Routes.Multiple.IntroductionSoundness

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes

namespace DLDS.Flow.MultiIntroInclude

set_option maxHeartbeats 3000000

theorem root_membership (variant : DLDS.Flow.OnGraph.Variant) (d : Graph)
    (valid : DLDS.Flow.SingleIntroductionReference.Guarded.FlowRef d) (root : Vertex) (listed : root ∈ d.NODES)
    (terminal : Graph.neighborhood.outgoing root d = []) (result : _root_.DLDS.Flow.Routes.Route) :
    result ∈ DLDS.Flow.OnGraph.evaluateAt variant d (stdFuel d) root ↔
      result ∈ DLDS.Flow.SingleIntroductionReference.Guarded.routes d (stdFuel d) root := by
  let fuel := stdFuel d - 1
  have enough : stdFuel d = fuel + 1 := by
    dsimp [fuel]
    unfold stdFuel
    omega
  have mine : DLDS.Flow.OnGraph.evaluateAt variant d (stdFuel d) root =
      DLDS.Flow.OnGraph.step variant d (DLDS.Flow.SingleIntroductionReference.Guarded.routes d fuel) root := by
    conv_lhs => rw [enough, DLDS.Flow.OnGraph.evaluateAt]
    apply DLDS.Flow.OnGraph.step_congr
    intro u predecessor
    exact nonterminal_routes_identity variant d valid.1 fuel u
      (mem_predsOf_mem_nodes valid.1 predecessor)
      (predecessor_nonterminal d root u predecessor)
  have reference : DLDS.Flow.SingleIntroductionReference.Guarded.routes d (stdFuel d) root =
      DLDS.Flow.Kernel.tagged.step d (DLDS.Flow.SingleIntroductionReference.Guarded.routes d fuel) root := by
    conv_lhs => rw [enough]
    rfl
  rw [mine, reference]
  cases shape : DLDS.Flow.OnGraph.multiIntroShapeB d root with
  | false => simp [DLDS.Flow.OnGraph.step, shape]
  | true =>
    have live : DLDS.Flow.Kernel.tagged.step d (DLDS.Flow.SingleIntroductionReference.Guarded.routes d fuel) root ≠ [] := by
      rw [← reference]
      exact ((DLDS.Flow.SingleIntroductionReference.Guarded.rootsB_iff d).mp valid.2.2 root listed
        (by simp [terminal])).1
    obtain ⟨u, predecessors⟩ := singleton_of_live_multi_terminal d root
      (DLDS.Flow.SingleIntroductionReference.Guarded.routes d fuel) shape terminal live
    exact terminal_step_membership variant d root u (DLDS.Flow.SingleIntroductionReference.Guarded.routes d fuel)
      shape terminal predecessors result

theorem reference_included (variant : DLDS.Flow.OnGraph.Variant) (d : Graph)
    (valid : DLDS.Flow.SingleIntroductionReference.Guarded.FlowRef d) : DLDS.Flow.OnGraph.Valid variant d := by
  refine ⟨domain_of_reference_domain d valid.1, valid.2.1,
    (DLDS.Flow.OnGraph.rootsB_iff variant d).mpr ?_⟩
  intro root listed terminal
  have terminalEq := List.isEmpty_iff.mp terminal
  have prior := (DLDS.Flow.SingleIntroductionReference.Guarded.rootsB_iff d).mp valid.2.2 root listed terminal
  have membership := root_membership variant d valid root listed terminalEq
  constructor
  · obtain ⟨route, member⟩ := List.exists_mem_of_ne_nil _ prior.1
    intro empty
    have present := (membership route).mpr member
    simp [empty] at present
  · intro route member
    exact prior.2 route ((membership route).mp member)

theorem flowRef_implies_general (d : Graph) :
    DLDS.Flow.SingleIntroductionReference.Guarded.FlowRef d → DLDS.Flow.OnGraph.Valid .general d :=
  reference_included .general d

end DLDS.Flow.MultiIntroInclude

end
section
/-- Validity on the graph alone, in the general variant. -/
def DLDS.Flow.ValidOnGraph (d : Graph) : Prop := DLDS.Flow.OnGraph.Valid .general d

namespace DLDS.Flow.ValidOnGraph

theorem of_reference (d : Graph) : DLDS.Flow.SingleIntroductionReference.Guarded.FlowRef d → DLDS.Flow.ValidOnGraph d :=
  DLDS.Flow.MultiIntroInclude.flowRef_implies_general d


end DLDS.Flow.ValidOnGraph

end
