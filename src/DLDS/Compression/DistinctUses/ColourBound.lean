import DLDS.Compression.DistinctUses.ColourPreservation


open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Flow.Compact (Colours)
open DLDS.Compression (Skip)

namespace DLDS.Compression.DistinctUses

theorem contraction_colours (phase : Phase) (s : State) (u v : Vertex)
    (a : DLDS.Compression.Adaptive.Action s) (bound : Nat)
    (different : u ≠ v) (same : u.FORMULA = v.FORMULA) (before : Colours s.graph bound)
    (chosen : DLDS.Compression.GuardedContraction.action phase s u v = some a) :
    Colours a.next.graph (bound + 2) := by
  cases phase with
  | mde => exact DLDS.Flow.Compact.action_colours .mde s u v a bound different same before chosen
  | mue =>
    cases matched : DLDS.Compression.Contraction.plan s.graph u v with
    | error message =>
      simp only [DLDS.Compression.GuardedContraction.action, matched] at chosen
      exact DLDS.Flow.Compact.action_colours .mue s u v a bound different same before chosen
    | ok p =>
      simp only [DLDS.Compression.GuardedContraction.action, matched] at chosen
      split at chosen
      · exact DLDS.Flow.Compact.action_colours .mue s u v a bound different same before chosen
      · split at chosen
        · cases chosen
          exact DLDS.Flow.Compact.deduction_colours s u v p bound before matched
        · contradiction

theorem empty_action_colours (phase : Phase) (s : State) (u v : Vertex)
    (a : DLDS.Compression.Adaptive.Action s) (bound : Nat)
    (different : u ≠ v) (same : u.FORMULA = v.FORMULA) (before : Colours s.graph bound)
    (chosen : DLDS.Compression.EmptyRoute.action phase s u v = some a) :
    Colours a.next.graph (bound + 2) := by
  cases selected : DLDS.Compression.GuardedContraction.action phase s u v with
  | some b =>
    simp only [DLDS.Compression.EmptyRoute.action, selected] at chosen
    cases chosen
    exact contraction_colours phase s u v _ bound different same before selected
  | none => cases phase with
    | mde => simp [DLDS.Compression.EmptyRoute.action, selected] at chosen
    | mue =>
      cases matched : DLDS.Compression.EmptyRoute.plan s.graph u v with
      | error message => simp [DLDS.Compression.EmptyRoute.action, selected, matched] at chosen
      | ok p =>
        simp only [DLDS.Compression.EmptyRoute.action, selected, matched] at chosen
        split at chosen
        · cases chosen
          exact writer_colours s u v p bound before (empty_plan_colours _ _ _ _ _ before matched)
        · contradiction


end DLDS.Compression.DistinctUses
