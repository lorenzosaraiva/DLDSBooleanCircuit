import DLDS.Flow.Receiver.CombinedChecks.Views
import DLDS.Flow.Validity.Bridges.RuleRows


namespace DLDS.Flow
open DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Flow.DerivedProductions

/-- The plain seed and all distinct addresses arriving at the vertex. -/
def seedsAt (g : Graph) (v : Vertex) : List (Seed Vertex) :=
  (Export.pool g v).eraseDups

/-- All typed introduction shapes and all ordered elimination shapes, with the specified seeds. -/
def entriesAt (derivedSeeds : Bool) (g : Graph) (v : Vertex) : _root_.DLDS.Flow.ProductionList :=
  let incoming := Graph.neighborhood.incoming v g
  let allSeeds := seedsAt g v
  let addressed := if derivedSeeds then allSeeds.filter (· != .plain) else []
  let introductions := incoming.flatMap (introductionRules v)
  let eliminations := incoming.flatMap fun major => incoming.map fun minor =>
    DLDS.Flow.ProductionFlow.Rule.elim (portOf major) (portOf minor) []
  let rules := .hyp allSeeds :: ((introductions ++ eliminations).map (Export.withSeeds · addressed))
  rules.map fun p => (v,p)

def productionsWithSeeds (derivedSeeds : Bool) (g : Graph) : _root_.DLDS.Flow.ProductionList :=
  ((g.NODES.flatMap (entriesAt derivedSeeds g)).eraseDups).filter fun e => authorizedB g e.1 e.2

/-- Include all available addressed seeds on derived rows. -/
def productions := productionsWithSeeds true

theorem productions_authorized (g : Graph) (v : Vertex) (p : Production) (h : (v,p) ∈ productions g) :
    authorizedB g v p = true := (List.mem_filter.mp h).2

open Routes DLDS.Compression.HorizontalCompressionInput

/-- Graph validity using all authorized production shapes and their graph-determined seeds. -/
def Valid (g : Graph) : Prop := _root_.DLDS.Flow.ValidWith (productions g) g

/-- Check well-formedness and discharge on the shared rows of the full table. -/
def validB (g : Graph) : Bool :=
  wellFormedB g && Certificate.rootsClosedB g ⟨g, Kernel.computedRows (ProductionRows.kernel (productions g)) g (stdFuel g)⟩

theorem validB_iff (g : Graph) : validB g = true ↔ Valid g := by
  rw [validB, OnGraph.KernelCertificate.shared_certificate_eq, Bool.and_eq_true]
  constructor
  · rintro ⟨formed, roots⟩
    refine ⟨formed, domain_levels g formed, (Kernel.rootsB_iff ..).mpr ?_⟩
    intro v hv term
    have h := (Certificate.universalRootDischargeProfileB_iff ..).mp roots v hv term
    rwa [Certificate.generated_stored _ _ formed v hv] at h
  · rintro ⟨formed, levels, roots⟩
    refine ⟨formed, (Certificate.universalRootDischargeProfileB_iff ..).mpr ?_⟩
    intro v hv term
    rw [Certificate.generated_stored _ _ formed v hv]
    exact (Kernel.rootsB_iff ..).mp roots v hv term

end DLDS.Flow
