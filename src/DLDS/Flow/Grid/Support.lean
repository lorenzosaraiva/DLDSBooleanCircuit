import DLDS.Flow.Routes.Route.Algebra
import DLDS.Size.Bits.ResidualSuffixes

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Certificate.Local
namespace DLDS.Flow.ProductionRows

def Represented (d : Graph) (fs : List Formula) (r : _root_.DLDS.Flow.Routes.Route) : Prop :=
  CanonicalDep r.1 ∧ (∀ f ∈ r.1, f ∈ fs) ∧ DLDS.Flow.FlowSize.ResidualAllowed d r.2

theorem step_represented (productionList : ProductionEntries) (d : Graph) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (v : Vertex) (fs : List Formula) (source : v.FORMULA ∈ fs)
    (inputs : ∀ u ∈ predsOf d v, ∀ r ∈ prior u, Represented d fs r)
    (r : _root_.DLDS.Flow.Routes.Route) (member : r ∈ step productionList d prior v) : Represented d fs r := by
  cases (mem_step_iff _ _ _ _ _).mp member with
  | hyp selected seedMember =>
    refine ⟨normalizeDep_canonical _,?_,selected_seed selected seedMember⟩
    intro f hf
    have same : f = v.FORMULA := by simpa using hf
    simpa [same] using source
  | intro selected input crossing word =>
    have before := inputs _ (selected_pred selected (by simp [Rule.inputs])) _ input
    refine ⟨depRemove_canonical _ _,?_,?_⟩
    · intro f hf; exact before.2.1 f (mem_depRemove.mp hf).1
    · exact continuation_residual d _ _ _
        (DLDS.Flow.FlowSize.suffix_allowed d before.2.2 (cross_suffix _ _ crossing))
        (fun seed hs => selected_seed selected hs) word
  | elim selected left right majorCross minorCross word =>
    have hm := inputs _ (selected_pred selected (by simp [Rule.inputs])) _ left
    have hn := inputs _ (selected_pred selected (by simp [Rule.inputs])) _ right
    refine ⟨mergeDependencies_canonical _ _,?_,?_⟩
    · intro f hf
      rcases mem_mergeDependencies.mp hf with h | h
      · exact hn.2.1 f h
      · exact hm.2.1 f h
    · exact continuation_residual d _ _ _
        (DLDS.Flow.FlowSize.suffix_allowed d hm.2.2 (cross_suffix _ _ majorCross))
        (fun seed hs => selected_seed selected hs) word

theorem evaluate_represented (productionList : ProductionEntries) (d : Graph) (fuel : Nat) (v : Vertex)
    (source : v.FORMULA ∈ DLDS.Flow.RefinedEval.formulas d) :
    ∀ r ∈ evaluate productionList d fuel v, Represented d (DLDS.Flow.RefinedEval.formulas d) r := by
  induction fuel generalizing v with
  | zero => intro r h; contradiction
  | succ fuel ih =>
    exact step_represented productionList d _ v _ source (fun u hu =>
      ih u (DLDS.Flow.FaithfulKeyed.predecessor_formula_supported d v u hu))

theorem evaluate_basis_represented (productionList : ProductionEntries) (d : Graph) (fuel : Nat) (v : Vertex) :
    ∀ r ∈ evaluate productionList d fuel v, Represented d (DLDS.Flow.RefinedEval.formulas (DLDS.Flow.GridToken.basisGraph d v)) r := by
  cases fuel with
  | zero => intro r h; contradiction
  | succ fuel =>
    apply step_represented productionList d _ v _
      ((DLDS.Flow.GridToken.basis_mem d v v.FORMULA).mpr (Or.inl rfl))
    intro u hu r hr
    have h := evaluate_represented productionList d fuel u
      (DLDS.Flow.FaithfulKeyed.predecessor_formula_supported d v u hu) r hr
    exact ⟨h.1,fun f hf => (DLDS.Flow.GridToken.basis_mem d v f).mpr (Or.inr (h.2.1 f hf)),h.2.2⟩

theorem evaluate_residual_dictionary (productionList : ProductionEntries) (d : Graph) (fuel : Nat) (v : Vertex)
    (r : _root_.DLDS.Flow.Routes.Route) (member : r ∈ evaluate productionList d fuel v) : r.2 ∈ DLDS.Flow.FlowSize.residuals d :=
  DLDS.Flow.FlowSize.residual_member d _ (evaluate_basis_represented productionList d fuel v r member).2.2

end DLDS.Flow.ProductionRows
