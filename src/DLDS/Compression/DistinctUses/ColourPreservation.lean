import DLDS.Compression.Export.CompactColours
import DLDS.Compression.DistinctUses.Driver

 

open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Flow.Compact (Colours)

namespace DLDS.Compression.DistinctUses

def PlanColours (p : DLDS.Compression.Contraction.Plan) (bound : Nat) : Prop :=
  p.leftColour ≤ bound + 2 ∧ p.rightColour ≤ bound + 2 ∧
    ∀ e ∈ p.leftOutgoing, e.COLOUR ≤ bound

theorem deduction_plan_colours (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (bound : Nat) (before : Colours d bound) (matched : DLDS.Compression.Contraction.plan d u v = .ok p) :
    PlanColours p bound := by
  have channels := DLDS.Flow.Compact.deduction_channels ⟨d, []⟩ u v p bound before matched
  refine ⟨channels.1, channels.2, ?_⟩
  intro e he
  have boundary := DLDS.Flow.Fusion.matched_boundary d u v p matched
  rw [boundary.outgoingLeft] at he
  exact before e (List.mem_filter.mp he).1

theorem mark_colours (d : Graph) (bound : Nat) (before : Colours d bound) :
    Colours (DLDS.Compression.EmptyRoute.mark d) bound := by
  intro e he
  obtain ⟨prior, ho, rfl⟩ := List.mem_map.mp he
  have hb := before prior ho
  unfold DLDS.Compression.EmptyRoute.markEdge
  split <;> exact hb

theorem unmark_colour (d : Graph) (e : Deduction) :
    (DLDS.Compression.EmptyRoute.unmark d e).COLOUR = e.COLOUR := by
  unfold DLDS.Compression.EmptyRoute.unmark
  split <;> rfl

theorem empty_plan_colours (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (bound : Nat) (before : Colours d bound) (matched : DLDS.Compression.EmptyRoute.plan d u v = .ok p) :
    PlanColours p bound := by
  unfold DLDS.Compression.EmptyRoute.plan at matched
  cases hp : DLDS.Compression.Contraction.plan (DLDS.Compression.EmptyRoute.mark d) u v with
  | error message => simp [hp, Except.map] at matched
  | ok q =>
    simp only [hp, Except.map, Except.ok.injEq] at matched
    subst p
    have hb := deduction_plan_colours (DLDS.Compression.EmptyRoute.mark d) u v q bound (mark_colours d bound before) hp
    refine ⟨hb.1, hb.2.1, ?_⟩
    intro e he
    obtain ⟨prior, ho, rfl⟩ := List.mem_map.mp he
    rw [unmark_colour]
    exact hb.2.2 prior ho

theorem writer_colours (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (bound : Nat) (before : Colours s.graph bound) (channels : PlanColours p bound) :
    Colours (DLDS.Compression.Ancestry.deduction s u v p).graph (bound + 2) := by
  intro e he
  change e ∈ (DLDS.Compression.Contraction.rewrite s.graph u v p).EDGES at he
  simp only [DLDS.Compression.Contraction.rewrite] at he
  obtain ⟨prior, ho, rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp he)
  change prior.COLOUR ≤ bound + 2
  rcases List.mem_append.mp ho with retained | uses
  · exact (before prior (List.mem_filter.mp retained).1).trans (by omega)
  · split at uses
    · simp only [List.mem_singleton] at uses
      subst prior
      exact Nat.zero_le _
    · rcases List.mem_append.mp uses with left | right
      · obtain ⟨original, member, rfl⟩ := List.mem_map.mp left
        dsimp only
        split
        · exact (channels.2.2 original member).trans (by omega)
        · exact channels.1
      · simp only [List.mem_singleton] at right
        subst prior
        exact channels.2.1

theorem changed_consumer_colours (d : Graph) (right : Deduction) (consumer : Vertex)
    (bound : Nat) (before : Colours d bound) :
    Colours (dlds (d.NODES ++ [consumer])
      (d.EDGES.map fun e => if e == right then { e with END := consumer } else e)
      d.PATHS) bound := by
  intro e he
  obtain ⟨prior, ho, rfl⟩ := List.mem_map.mp he
  split <;> exact before prior ho

theorem distinct_using_colours
    (matcher : Graph → Vertex → Vertex → Except String DLDS.Compression.Contraction.Plan)
    (bounded : ∀ d u v p bound, Colours d bound → matcher d u v = .ok p → PlanColours p bound)
    (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (bound : Nat) (before : Colours d bound) (matched : distinctPlanUsing matcher d u v = .ok p) :
    PlanColours p bound := by
  simp only [distinctPlanUsing, Bind.bind, Except.bind] at matched
  split at matched
  · rename_i ro outgoing
    split at matched
    · contradiction
    · rename_i q selected
      split at matched
      · contradiction
      · cases matched
        exact bounded _ u v q bound (changed_consumer_colours d ro _ bound before) selected
  · contradiction

theorem distinct_plan_colours (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (bound : Nat) (before : Colours d bound) (matched : distinctPlan d u v = .ok p) :
    PlanColours p bound := by
  unfold distinctPlan at matched
  split at matched
  · rename_i q selected
    cases matched
    exact distinct_using_colours DLDS.Compression.Contraction.plan deduction_plan_colours d u v p bound before selected
  · exact distinct_using_colours DLDS.Compression.EmptyRoute.plan empty_plan_colours d u v p bound before matched

theorem plan_colours (s : State) (u v : Vertex) (next : State)
    (bound : Nat) (before : Colours s.graph bound) (chosen : plan s u v = .ok next) :
    Colours next.graph (bound + 2) := by
  simp only [plan, Bind.bind, Except.bind] at chosen
  split at chosen
  · contradiction
  · cases hp : distinctPlan s.graph u v with
    | error message => simp [hp, pure, Except.pure] at chosen
    | ok p =>
      simp only [hp, pure, Except.pure, Except.ok.injEq] at chosen
      cases chosen
      exact writer_colours s u v p bound before (distinct_plan_colours _ _ _ _ _ before hp)

end DLDS.Compression.DistinctUses
