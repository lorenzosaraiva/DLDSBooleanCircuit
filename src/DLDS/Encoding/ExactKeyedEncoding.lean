import DLDS.Encoding.ExactSummaryAlgebra
import DLDS.Flow.Routes.RefinedOccurrenceEvaluator
import DLDS.Graph.DLDS

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes

namespace DLDS.Flow.LambdaKeyed

private theorem decoded_map_mem (formulas deps : List Formula) (formula : Formula) :
    formula ∈ ((formulas.zip (formulas.map fun f => decide (f ∈ deps))).filterMap
      fun (f, bit) => if bit then some f else none) ↔
      formula ∈ formulas ∧ formula ∈ deps := by
  induction formulas with
  | nil => simp
  | cons f rest ih =>
      by_cases present : f ∈ deps
      · simp only [List.map_cons, List.zip_cons_cons, List.filterMap_cons]
        simp [present, ih]
        aesop
      · simp only [List.map_cons, List.zip_cons_cons, List.filterMap_cons]
        simp [present, ih]
        aesop

theorem decode_depVector_mem (d : Graph) (deps : Dep) (formula : Formula) :
    formula ∈ DLDS.Flow.KeyedEval.decode d (depVector (DLDS.Flow.RefinedEval.formulas d) deps) ↔
      formula ∈ DLDS.Flow.RefinedEval.formulas d ∧ formula ∈ deps := by
  simpa [DLDS.Flow.KeyedEval.decode, depVector] using decoded_map_mem (DLDS.Flow.RefinedEval.formulas d) deps formula


end DLDS.Flow.LambdaKeyed

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes
namespace DLDS.Flow.FaithfulKeyed


def ClosedRoutes (routes : List _root_.DLDS.Flow.Routes.Route) : Prop :=
  (∃ route, route ∈ routes) ∧ ∀ route ∈ routes, route.1 = [] ∧ route.2 = []

theorem SummaryEq.closed_iff {left right : List _root_.DLDS.Flow.Routes.Route}
    (h : SummaryEq left right) : ClosedRoutes left ↔ ClosedRoutes right := by
  have transfer : ∀ xs ys : List _root_.DLDS.Flow.Routes.Route, SummaryEq xs ys →
      ClosedRoutes xs → ClosedRoutes ys := by
    intro xs ys hs hc
    constructor
    · obtain ⟨r, hr⟩ := hc.1
      obtain ⟨s, hs, _⟩ := (hs.1 r.2).mp ⟨r, hr, rfl⟩
      exact ⟨s, hs⟩
    · intro r hr
      constructor
      · apply List.eq_nil_iff_forall_not_mem.mpr
        intro f hf
        obtain ⟨s, hs', _, bit⟩ := (hs.2 r.2 f).mpr ⟨r, hr, rfl, hf⟩
        rw [(hc.2 s hs').1] at bit
        exact List.not_mem_nil bit
      · obtain ⟨s, hs', key⟩ := (hs.1 r.2).mpr ⟨r, hr, rfl⟩
        exact key.symm.trans (hc.2 s hs').2
  exact ⟨transfer left right h, transfer right left h.symm⟩

private theorem decoded_zip_eq_nil (formulas : List Formula) (bits : List Bool)
    (lengths : formulas.length = bits.length) :
    ((formulas.zip bits).filterMap fun (f, b) => if b then some f else none) = [] ↔
      bits.all (!·) = true := by
  induction formulas generalizing bits with
  | nil =>
      have hb : bits = [] := List.length_eq_zero_iff.mp lengths.symm
      subst bits
      simp
  | cons f fs ih =>
      cases bits with
      | nil => simp at lengths
      | cons b bs =>
          have rest : fs.length = bs.length := Nat.succ.inj lengths
          cases b <;> simp [ih bs rest]

theorem decode_eq_nil_iff (d : Graph) (vector : DLDS.Flow.KeyedEval.Vector d) :
    DLDS.Flow.KeyedEval.decode d vector = [] ↔ vector.toList.all (!·) = true := by
  exact decoded_zip_eq_nil (DLDS.Flow.RefinedEval.formulas d) vector.toList vector.2.symm

theorem closedRoutes_iff_bool (routes : List _root_.DLDS.Flow.Routes.Route) :
    ClosedRoutes routes ↔
      (!routes.isEmpty && routes.all fun route => route.1.isEmpty && route.2.isEmpty) = true := by
  simp only [ClosedRoutes, Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true,
    List.isEmpty_iff]
  cases routes with
  | nil => simp
  | cons r rs => simp


end DLDS.Flow.FaithfulKeyed

end
