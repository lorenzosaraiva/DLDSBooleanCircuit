import DLDS.Flow.MixedDomain.Definition
import DLDS.Flow.Routes.Multiple.IntroductionDAG

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.OnGraph
namespace DLDS.Flow
set_option maxHeartbeats 3000000

theorem predecessor_props (d : Graph) (domain : _root_.DLDS.Flow.WellFormed d)
    {v u : Vertex} (member : u ∈ predsOf d v) :
    u ∈ d.NODES ∧ u.LEVEL = v.LEVEL+1 := by
  obtain ⟨e, incoming, start⟩ := predsOf_has_edge member
  have edgeMember := mem_incoming_mem_edges v d incoming
  have ending := mem_incoming_end_eq v d incoming
  constructor
  · rw [← start]
    exact (domain_endpoints d domain e edgeMember).1
  · rw [← start, ← ending]
    exact domain_levels d domain e edgeMember

theorem kernel_memo_eq_spec (k : _root_.DLDS.Flow.Kernel) (d : Graph)
    (domain : _root_.DLDS.Flow.WellFormed d) : ∀ fuel,
    DLDS.Flow.Kernel.memoAt k d fuel = DLDS.Flow.Kernel.specificationProductions k d fuel := by
  intro fuel
  induction fuel with
  | zero => rfl
  | succ fuel ih =>
    simp only [DLDS.Flow.Kernel.memoAt, ih, DLDS.Flow.Kernel.specificationProductions]
    apply List.map_congr_left
    intro v listed
    apply congrArg (Prod.mk v)
    apply k.congr
    intro u member
    exact DLDS.Flow.Kernel.lookup_spec k d fuel (predecessor_props d domain member).1

theorem kernel_succ_stable (k : _root_.DLDS.Flow.Kernel) (d : Graph)
    (domain : _root_.DLDS.Flow.WellFormed d) : ∀ v ∈ d.NODES, ∀ fuel,
    countAbove d v < fuel →
    DLDS.Flow.Kernel.evaluateAt k d (fuel+1) v = DLDS.Flow.Kernel.evaluateAt k d fuel v := by
  have key : ∀ n, ∀ v ∈ d.NODES, countAbove d v = n → ∀ fuel,
      countAbove d v < fuel →
      DLDS.Flow.Kernel.evaluateAt k d (fuel+1) v = DLDS.Flow.Kernel.evaluateAt k d fuel v := by
    intro n
    induction n using Nat.strong_induction_on with
    | _ n ih =>
      intro v listed count fuel bound
      have fuelEq : fuel = (fuel-1)+1 := by omega
      rw [DLDS.Flow.Kernel.evaluateAt]
      conv_rhs => rw [fuelEq, DLDS.Flow.Kernel.evaluateAt]
      apply k.congr
      intro u member
      obtain ⟨ulisted, level⟩ := predecessor_props d domain member
      have smaller := countAbove_lt_of_level_succ d ulisted level
      have stable := ih (countAbove d u) (by omega) u ulisted rfl (fuel-1) (by omega)
      rw [fuelEq]
      exact stable
  intro v listed fuel bound
  exact key (countAbove d v) v listed rfl fuel bound

theorem kernel_standard_fixed (k : _root_.DLDS.Flow.Kernel) (d : Graph)
    (domain : _root_.DLDS.Flow.WellFormed d) (v : Vertex) (listed : v ∈ d.NODES) :
    k.step d (DLDS.Flow.Kernel.evaluateAt k d (stdFuel d)) v =
      DLDS.Flow.Kernel.evaluateAt k d (stdFuel d) v :=
  kernel_succ_stable k d domain v listed (stdFuel d)
    (by have bound := countAbove_le d v; unfold stdFuel; omega)

theorem kernel_fixed_eq_evaluate (k : _root_.DLDS.Flow.Kernel) (d : Graph)
    (domain : _root_.DLDS.Flow.WellFormed d) (stored : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (fixed : ∀ v ∈ d.NODES, stored v = k.step d stored v) :
    ∀ fuel v, v ∈ d.NODES → countAbove d v < fuel →
      stored v = DLDS.Flow.Kernel.evaluateAt k d fuel v := by
  intro fuel
  induction fuel with
  | zero => intro v listed bound; omega
  | succ fuel ih =>
    intro v listed bound
    rw [fixed v listed, DLDS.Flow.Kernel.evaluateAt]
    apply k.congr
    intro u member
    obtain ⟨ulisted, level⟩ := predecessor_props d domain member
    have smaller := countAbove_lt_of_level_succ d ulisted level
    exact ih u ulisted (by omega)


end DLDS.Flow
