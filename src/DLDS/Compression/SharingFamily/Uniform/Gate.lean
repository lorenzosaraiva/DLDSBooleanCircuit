import DLDS.Compression.SharingFamily.Uniform.Frame
import DLDS.Flow.MixedDomain.Validity
import DLDS.NonHamiltonicity.GraphData

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow
open DLDS.Compression.SharingFamily.Prefix (originalRoot root_level root_formula)
namespace DLDS.Compression.Ancestry.AncestrySchedule

theorem Frame.domain {k s} (h : Frame k s) : _root_.DLDS.Flow.WellFormed s.graph := by
  apply domain_of_presented s.graph s.productionList h.levels h.incidence.attached h.incidence.presented
  intro e he
  exact (DLDS.Compression.SharingFamily.Preservation.and_true.mp (List.all_eq_true.mp h.incidence.authorized e he)).2

theorem Frame.unique {k s} (h : Frame k s) : DLDS.Compression.MixedEliminationContraction.uniqueNumbers s.graph=true := by
  simp only [DLDS.Compression.MixedEliminationContraction.uniqueNumbers,← DLDS.Compression.CompressionStructure.cardinality_eraseDups,
    List.toFinset_card_of_nodup h.numbers,List.length_map,beq_self_eq_true]

theorem Frame.root {k s} (h : Frame k s) :
    originalRoot k∈s.graph.NODES ∧ Graph.neighborhood.outgoing (originalRoot k) s.graph=[] := by
  refine ⟨h.shape.1,?_⟩
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro e he
  have pair : e∈s.graph.EDGES ∧ e.START=originalRoot k := by simpa [outgoing_eq_filter] using he
  have lev := h.levels e pair.1
  rw [pair.2,root_level] at lev
  omega

theorem Frame.terminal {k s} (h : Frame k s) (v : Vertex)
    (listed : v∈s.graph.NODES) (terminal : Graph.neighborhood.outgoing v s.graph=[]) : v=originalRoot k := by
  apply h.shape.2.1 v listed
  by_contra notZero
  obtain ⟨e,he,ev⟩ := h.shape.2.2 v listed (by omega)
  have member : e∈Graph.neighborhood.outgoing v s.graph := by
    rw [outgoing_eq_filter,List.mem_filter]
    exact ⟨he,by simpa using ev⟩
  rw [terminal] at member
  contradiction

theorem Frame.zero_closed {k s} (h : Frame k s) (fuel : Nat) (v : Vertex)
    (zero : v.LEVEL=0) (r : _root_.DLDS.Flow.Routes.Route)
    (member : r∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel v) : r.1=[] ∧ r.2=[] := by
  have deps := DLDS.Flow.AuthorizedDependencyCoherence.evaluate_dependencies
    (DLDS.Flow.AuthorizedDependencyCoherence.enabled_of_productionList h.coherent) fuel v r
    (DLDS.Flow.SeedFirstProduction.evaluate_subset _ _ fuel v member)
  exact ⟨deps.trans (DLDS.Compression.Fan.zero_assignment k v zero),
    level_zero_words _ _ h.levels (realized_fit h.levels h.realized) v zero fuel r member⟩

theorem Frame.valid_iff_live {k s} (h : Frame k s) :
    _root_.DLDS.Flow.SeedFirstValid s.productionList s.graph ↔
      DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph (stdFuel s.graph) (originalRoot k)≠[] := by
  constructor
  · intro valid
    exact ((DLDS.Flow.Kernel.rootsB_iff _ _).mp valid.2.2 _ h.root.1 (by rw [h.root.2]; rfl)).1
  · intro live
    refine ⟨h.domain,h.levels,(DLDS.Flow.Kernel.rootsB_iff _ _).mpr ?_⟩
    intro v listed terminal
    have eq := h.terminal v listed (List.isEmpty_iff.mp terminal)
    subst v
    exact ⟨live,fun r hr=>h.zero_closed _ _ (root_level k) r hr⟩

theorem Frame.gate_iff_live {k s} (h : Frame k s) :
    sharedGate s=true ↔
      DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph (stdFuel s.graph) (originalRoot k)≠[] := by
  have checked : DLDS.Flow.Certificate.check (DLDS.Flow.SeedFirstProduction.kernel s.productionList) s.graph (certificate s)=true ↔
      _root_.DLDS.Flow.SeedFirstValid s.productionList s.graph := by
    rw [certificate_eq]
    constructor
    · intro checked
      exact DLDS.Flow.Certificate.formation_valid _ _ _ ((DLDS.Flow.Certificate.check_iff _ _ _).mp checked)
    · intro valid
      exact (DLDS.Flow.Certificate.check_iff _ _ _).mpr (DLDS.Flow.Certificate.generated_formation _ _ valid)
  simp only [sharedGate,Bool.and_eq_true,h.unique,h.incidence.authorized,checked,h.valid_iff_live,true_and]

theorem Frame.route_at_standard {k s} (h : Frame k s) (v : Vertex) (listed : v∈s.graph.NODES)
    (fuel : Nat) (r : _root_.DLDS.Flow.Routes.Route) (member : r∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel v) :
    r∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph (stdFuel s.graph) v := by
  have lifted := DLDS.Flow.Readings.evaluate_mono s.productionList s.graph fuel (max fuel (stdFuel s.graph))
    (Nat.le_max_left _ _) v member
  rw [DLDS.Flow.Readings.standard s.productionList s.graph h.domain v listed _ (Nat.le_max_right _ _)] at lifted
  exact lifted


end DLDS.Compression.Ancestry.AncestrySchedule
