import DLDS.Flow.Routes.Multiple.IntroductionModel

 

open DLDS.Flow.Semantic DLDS.Flow.Routes
namespace DLDS.Flow

/-- The premises of the vertex have the shape of an elimination, of a single introduction, or of a multiple introduction. -/
def derivedShapeB (d : Graph) (v : Vertex) : Bool :=
  (!(predsOf d v).isEmpty && !(elimPairsAt d v).isEmpty) ||
  (match Graph.neighborhood.incoming v d, v.FORMULA with
   | [p], .implication _ b => decide (p.START.FORMULA=b) && (elimPairsAt d v).isEmpty
   | _, _ => false) ||
  (match v.FORMULA with
   | .implication _ b => (elimPairsAt d v).isEmpty &&
       decide (2 ≤ (Graph.neighborhood.incoming v d).length) &&
       (Graph.neighborhood.incoming v d).all fun e => e.START.FORMULA == b
   | _ => false)

/-- Checks unit levels and listed deduction endpoints. An internal vertex must have an allowed elimination or introduction shape, or be hypothesis-marked with a derived shape. -/
def _root_.DLDS.Flow.wellFormedB (d : Graph) : Bool :=
  (d.EDGES.all fun e => e.START.LEVEL == e.END.LEVEL+1) &&
  (d.EDGES.all fun e => d.NODES.contains e.START && d.NODES.contains e.END) &&
  (d.NODES.all fun v =>
    if !(Graph.neighborhood.incoming v d).isEmpty && !(Graph.neighborhood.outgoing v d).isEmpty then
      nodeElimShapeWideB d v || nodeIntroShapeB d v || DLDS.Flow.OnGraph.multiIntroShapeB d v ||
      (v.HYPOTHESIS && derivedShapeB d v)
    else true)
/-- The graph passes `wellFormedB`. -/
def _root_.DLDS.Flow.WellFormed (d : Graph) : Prop := _root_.DLDS.Flow.wellFormedB d = true

theorem prior_domain (d : Graph) (h : DLDS.Flow.OnGraph.Domain d) : _root_.DLDS.Flow.WellFormed d := by
  simp only [DLDS.Flow.OnGraph.Domain,_root_.DLDS.Flow.OnGraph.domainB,Bool.and_eq_true] at h
  simp only [_root_.DLDS.Flow.WellFormed,_root_.DLDS.Flow.wellFormedB,Bool.and_eq_true]
  refine ⟨h.1,?_⟩
  apply List.all_eq_true.mpr
  intro v hv
  have prior := List.all_eq_true.mp h.2 v hv
  split
  · rename_i active
    rw [if_pos active] at prior
    simp only [prior,Bool.true_or]
  · rfl

theorem domain_levels (d : Graph) (h : _root_.DLDS.Flow.WellFormed d) : _root_.DLDS.Flow.UnitLevels d := by
  simp only [_root_.DLDS.Flow.WellFormed,_root_.DLDS.Flow.wellFormedB,Bool.and_eq_true] at h
  intro e he
  exact beq_iff_eq.mp (List.all_eq_true.mp h.1.1 e he)

theorem domain_endpoints (d : Graph) (h : _root_.DLDS.Flow.WellFormed d) :
    ∀ e ∈ d.EDGES, e.START ∈ d.NODES ∧ e.END ∈ d.NODES := by
  simp only [_root_.DLDS.Flow.WellFormed,_root_.DLDS.Flow.wellFormedB,Bool.and_eq_true] at h
  intro e he
  simpa only [Bool.and_eq_true,List.contains_iff_mem] using List.all_eq_true.mp h.1.2 e he

/-- On the original domain the structural checker returns the identical bit. -/
theorem domain_agrees (d : Graph) (h : DLDS.Flow.OnGraph.Domain d) : _root_.DLDS.Flow.wellFormedB d = _root_.DLDS.Flow.OnGraph.domainB d :=
  (prior_domain d h).trans h.symm
end DLDS.Flow
