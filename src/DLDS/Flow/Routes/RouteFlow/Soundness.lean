import DLDS.Flow.Routes.ProductionRows

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.GridCertificateSoundness DLDS.Flow.FlowBranchingGridBridge
namespace DLDS.Flow.ProductionRows

theorem contribution_sound (d : Graph) (v : Vertex) (prod : Production)
    (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (ih : ∀ u r, r ∈ prior u → RouteND (spec prod) u r)
    (r : _root_.DLDS.Flow.Routes.Route) (member : r ∈ contribution d prior v prod) :
    RouteND (spec prod) v r := by
  unfold contribution at member
  split at member
  · rename_i permission
    have shape : typedB v prod = true := by
      have parts := permission
      simp only [authorizedB, Bool.and_eq_true] at parts
      exact parts.1.1
    let witness : Spec Vertex := ⟨Vertex.FORMULA, fun u => if u == v then prod else .hyp []⟩
    have typed : WellTyped witness := by
      intro u
      by_cases same : u = v
      · subst u
        simp only [witness, beq_self_eq_true, if_true]
        cases prod with
        | hyp seeds => trivial
        | intro a use seeds => simpa [typedB, beq_iff_eq] using shape
        | elim major minor seeds => simpa [typedB, beq_iff_eq] using shape
      · simp [witness, same]
    have selected : DLDS.Flow.ProductionFlow.step witness prior v = DLDS.Flow.ProductionFlow.step (spec prod) prior v := by
      simp only [DLDS.Flow.ProductionFlow.step, witness, spec, beq_self_eq_true, if_true]
    exact DLDS.Flow.ProductionFlow.step_sound witness typed prior ih v r (selected.symm ▸ member)
  · contradiction

theorem evaluate_sound (productionList : ProductionEntries) (d : Graph) :
    ∀ fuel v r, r ∈ evaluate productionList d fuel v →
      ∃ t : DLDS.NaturalDeduction.Tree, t.wellFormedB = true ∧ t.conclusion = v.FORMULA ∧
        _root_.DLDS.Flow.normalizeDep t.dependencies = r.1 := by
  intro fuel
  induction fuel with
  | zero => intro v r member; contradiction
  | succ n ih =>
      intro v r member
      change r ∈ step productionList d (evaluate productionList d n) v at member
      simp only [step, List.mem_eraseDups, List.mem_flatMap] at member
      obtain ⟨⟨atVertex, prod⟩, _, member⟩ := member
      split at member
      · exact contribution_sound d v prod _ ih r member
      · contradiction


end DLDS.Flow.ProductionRows
