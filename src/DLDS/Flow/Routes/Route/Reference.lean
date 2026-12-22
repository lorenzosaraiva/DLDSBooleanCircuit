import DLDS.Flow.Routes.Lambda.FlowModel
import DLDS.Flow.Routes.RouteFlow.EdgeDependencyCharacterization
import DLDS.Graph.DLDS

 



open DLDS.Flow.Semantic DLDS.Flow.Routes
namespace DLDS.Flow.SingleIntroductionReference.Guarded

def compressorLabel (edge : Deduction) : DLDS.Flow.LambdaFlow.Label :=
  if edge.DEPENDENCY.isEmpty then .Lambda else .Bits edge.DEPENDENCY

def compressorOverlay (d : Graph) : DLDS.Flow.LambdaFlow.LGraph := ⟨d, compressorLabel⟩

abbrev guard (d : Graph) : DLDS.Flow.LambdaFlow.Guard := DLDS.Flow.LambdaFlow.labelGuard (compressorOverlay d)

abbrev routes (d : Graph) (fuel : Nat) (v : Vertex) : List _root_.DLDS.Flow.Routes.Route :=
  DLDS.Flow.LambdaFlow.lambdaFlowAt (compressorOverlay d) fuel v

def rootsB (d : Graph) : Bool :=
  d.NODES.all fun v => !(Graph.neighborhood.outgoing v d).isEmpty ||
    (let profile := routes d (stdFuel d) v
     !profile.isEmpty && profile.all fun route => route.1.isEmpty && route.2.isEmpty)

def FlowRef (d : Graph) : Prop :=
  structuralValid d ∧ _root_.DLDS.Flow.UnitLevels d ∧ rootsB d = true


theorem rootsB_iff (d : Graph) : rootsB d = true ↔
    ∀ root ∈ d.NODES, (Graph.neighborhood.outgoing root d).isEmpty = true →
      routes d (stdFuel d) root ≠ [] ∧
      ∀ route ∈ routes d (stdFuel d) root, route.1 = [] ∧ route.2 = [] := by
  simp only [rootsB, List.all_eq_true, Bool.or_eq_true, Bool.and_eq_true,
    Bool.not_eq_true', List.isEmpty_eq_false_iff, List.isEmpty_iff]
  constructor
  · intro checked root member terminal
    exact (checked root member).resolve_left (by simp [terminal])
  · intro checked root member
    by_cases terminal : Graph.neighborhood.outgoing root d = []
    · exact Or.inr (checked root member terminal)
    · exact Or.inl (by simpa using terminal)


end DLDS.Flow.SingleIntroductionReference.Guarded
