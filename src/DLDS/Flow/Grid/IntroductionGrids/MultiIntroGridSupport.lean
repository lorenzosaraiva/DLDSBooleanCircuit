import DLDS.Encoding.RouteEncoding
import DLDS.Flow.Routes.Multiple.IntroductionSoundness

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Certificate.Local
namespace DLDS.Flow.OnGraph
set_option maxHeartbeats 3000000

theorem ordinaryEdge_dependency (d : Graph) (v : Vertex) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (e : Deduction) (r : _root_.DLDS.Flow.Routes.Route) (member : r ∈ ordinaryEdge d v prior e) :
    ∃ input ∈ prior e.START, ∃ alpha, r.1 = depRemove input.1 alpha := by
  cases formula : v.FORMULA with
  | atom symbol => simp [ordinaryEdge, formula] at member
  | implication alpha beta =>
    simp only [ordinaryEdge, formula] at member
    split at member
    · obtain ⟨input, hi, produced⟩ := List.mem_filterMap.mp member
      split at produced
      · obtain ⟨word, _, eq⟩ := Option.map_eq_some_iff.mp produced
        cases eq
        exact ⟨input, hi, alpha, rfl⟩
      · contradiction
    · contradiction

theorem reseedEdge_dependency (variant : Variant) (d : Graph) (v : Vertex)
    (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (e : Deduction) (r : _root_.DLDS.Flow.Routes.Route)
    (member : r ∈ reseedEdge variant d v prior e) :
    ∃ input ∈ prior e.START, ∃ alpha, r.1 = depRemove input.1 alpha := by
  cases formula : v.FORMULA with
  | atom symbol => simp [reseedEdge, formula] at member
  | implication alpha beta =>
    simp only [reseedEdge, formula] at member
    split at member
    · obtain ⟨input, hi, produced⟩ := List.mem_flatMap.mp member
      split_ifs at produced
      · obtain ⟨ancestor, _, eq⟩ := List.mem_map.mp produced
        subst r
        exact ⟨input, hi, alpha, rfl⟩
      · contradiction
    · contradiction

theorem step_supported (variant : Variant) (d : Graph) (v : Vertex)
    (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (fs : List Formula) (hv : v.FORMULA ∈ fs)
    (hp : ∀ u ∈ predsOf d v, DLDS.Flow.FaithfulKeyed.RoutesSupported fs (prior u)) :
    DLDS.Flow.FaithfulKeyed.RoutesSupported fs (step variant d prior v) := by
  intro r member f bit
  unfold step at member
  split at member
  · rw [List.mem_eraseDups] at member
    obtain ⟨e, he, produced⟩ := List.mem_flatMap.mp member
    have witness : ∃ input ∈ prior e.START, ∃ alpha, r.1 = depRemove input.1 alpha := by
      rcases List.mem_append.mp produced with ordinary | reseed
      · exact ordinaryEdge_dependency d v prior e r ordinary
      · exact reseedEdge_dependency variant d v prior e r reseed
    obtain ⟨input, hi, alpha, same⟩ := witness
    rw [same] at bit
    exact hp e.START (incoming_start_pred d v e he) input hi f (mem_depRemove.mp bit).1
  · exact DLDS.Flow.FaithfulKeyed.stepWith_supported d (DLDS.Flow.SingleIntroductionReference.Guarded.guard d)
      (DLDS.Flow.SingleIntroductionReference.Guarded.guard d) v prior fs hv hp r member f bit

theorem evaluateAt_supported (variant : Variant) (d : Graph) (fuel : Nat) (v : Vertex)
    (hv : v.FORMULA ∈ DLDS.Flow.RefinedEval.formulas d) :
    DLDS.Flow.FaithfulKeyed.RoutesSupported (DLDS.Flow.RefinedEval.formulas d) (evaluateAt variant d fuel v) := by
  induction fuel generalizing v with
  | zero => simp [evaluateAt, DLDS.Flow.FaithfulKeyed.RoutesSupported]
  | succ fuel ih =>
    exact step_supported variant d v _ _ hv (fun u hu =>
      ih u (DLDS.Flow.FaithfulKeyed.predecessor_formula_supported d v u hu))


theorem routes_canonical (variant : Variant) (d : Graph) (fuel : Nat) (v : Vertex)
    (r : _root_.DLDS.Flow.Routes.Route) (member : r ∈ evaluateAt variant d fuel v) : CanonicalDep r.1 := by
  obtain ⟨tree, _, _, same⟩ := evaluateAt_tree_dependencies variant d fuel v r member
  rw [← same]
  exact normalizeDep_canonical _


end DLDS.Flow.OnGraph
