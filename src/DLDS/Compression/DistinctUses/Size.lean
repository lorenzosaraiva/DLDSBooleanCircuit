import DLDS.Compression.DistinctUses.Driver
import DLDS.Size.Graph.TreeParameterBound

 

open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Size.GraphSymbolSize
open DLDS.Compression (Skip)

namespace DLDS.Compression.DistinctUses

theorem plan_parameters (s : State) (u v : Vertex) (next : State)
    (chosen : plan s u v = .ok next) :
    h next.graph ≤ h s.graph ∧ m next.graph ≤ m s.graph := by
  simp only [plan, Bind.bind, Except.bind] at chosen
  split at chosen
  · contradiction
  · cases hp : distinctPlan s.graph u v with
    | error message => simp [hp, pure, Except.pure] at chosen
    | ok p =>
      simp only [hp, pure, Except.pure, Except.ok.injEq] at chosen
      cases chosen
      exact DLDS.Compression.parameters_of_shapeKeys _ _ (DLDS.Compression.deduction_shapeKeys s u v p)


end DLDS.Compression.DistinctUses
