import DLDS.Compression.Driver.CombinedRoutesKernel
import DLDS.Size.Bits.FlowWordBudget

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.FlowBranchingGridBridge
open DLDS.Compression.SharingFamily.Prefix (originalRoot root_level)
namespace DLDS.Compression.Output

/-- The certificate computed for a state: its rows after the standard number of iterations. -/
def certificate (s : State) : _root_.DLDS.Flow.Certificate :=
  ⟨s.graph,_root_.DLDS.Flow.Kernel.computedRows (kernel s.productionList) s.graph (stdFuel s.graph)⟩

theorem certificate_eq (s : State) : certificate s=DLDS.Flow.Certificate.generateFor (kernel s.productionList) s.graph :=
  DLDS.Flow.OnGraph.KernelCertificate.shared_certificate_eq _ _
/-- The vertex numbers are distinct, every table entry is admitted, and the computed certificate passes. -/
def gate (s : State) : Bool :=
  DLDS.Compression.MixedEliminationContraction.uniqueNumbers s.graph && DLDS.Compression.SharingActions.authorized s && check s.productionList s.graph (certificate s)

/-- Bound every stored seed, using authorization and realized full paths. -/
theorem word_frame {k s} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) : DLDS.Flow.ProductionRows.WordFrame s.productionList := by
  intro x q entry seed member
  have auth := (DLDS.Compression.SharingFamily.Preservation.and_true.mp
    (List.all_eq_true.mp frame.incidence.authorized (x,q) entry)).2
  exact DLDS.Flow.selected_seed_fit
    (DLDS.Compression.Ancestry.realized_fit frame.levels frame.realized) ⟨entry,auth⟩ seed member

theorem zero_closed {k s} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (n : Nat) (x : Vertex)
    (zero : x.LEVEL=0) (r : _root_.DLDS.Flow.Routes.Route) (member : r∈evaluate s.productionList s.graph n x) :
    r.1=[] ∧ r.2=[] := by
  have deps := DLDS.Flow.AuthorizedDependencyCoherence.evaluate_dependencies
    (DLDS.Flow.AuthorizedDependencyCoherence.enabled_of_productionList frame.coherent) n x r member
  exact ⟨deps.trans (DLDS.Compression.Fan.zero_assignment k x zero),
    DLDS.Flow.ProductionRows.level_zero_exhausts s.productionList s.graph frame.levels (word_frame frame) x zero n r member⟩

theorem valid_iff_live {k s} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) : Valid s.productionList s.graph ↔
    evaluate s.productionList s.graph (stdFuel s.graph) (originalRoot k)≠[] := by
  constructor
  · intro valid
    exact ((DLDS.Flow.Kernel.rootsB_iff _ _).mp valid.2.2 _ frame.root.1 (by rw [frame.root.2]; rfl)).1
  · intro live
    refine ⟨frame.domain,frame.levels,(DLDS.Flow.Kernel.rootsB_iff _ _).mpr ?_⟩
    intro x listed terminal
    have eq := frame.terminal x listed (List.isEmpty_iff.mp terminal)
    subst x
    exact ⟨live,fun r hr=>zero_closed frame _ _ (root_level k) r hr⟩

theorem gate_iff_live {k s} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) : gate s=true ↔
    evaluate s.productionList s.graph (stdFuel s.graph) (originalRoot k)≠[] := by
  have checked : check s.productionList s.graph (certificate s)=true ↔ Valid s.productionList s.graph := by
    constructor
    · intro h
      exact DLDS.Flow.Certificate.formation_valid _ _ _ ((DLDS.Flow.Certificate.check_iff _ _ _).mp h)
    · intro h
      rw [certificate_eq]
      exact (DLDS.Flow.Certificate.check_iff _ _ _).mpr (DLDS.Flow.Certificate.generated_formation _ _ h)
  simp only [gate,Bool.and_eq_true,frame.unique,frame.incidence.authorized,checked,
    valid_iff_live frame,true_and]

theorem seedFirst_gate {k s} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (parent : sharedGate s=true) : gate s=true := by
  obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ (frame.gate_iff_live.mp parent)
  exact (gate_iff_live frame).mpr (List.ne_nil_of_mem (seedFirst_subset _ _ _ _ hr))

/-- Current mixed domain and first-lookup certificate, with the Union kernel. -/
theorem checked_root_derives (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph)
    (c : _root_.DLDS.Flow.Certificate) (accepted : check productionList d c=true)
    (x : Vertex) (listed : x∈d.NODES) (terminal : (Graph.neighborhood.outgoing x d).isEmpty=true) :
    DLDS.NaturalDeduction.Derives [] x.FORMULA := by
  have valid := DLDS.Flow.Certificate.formation_valid _ _ _
    ((DLDS.Flow.Certificate.check_iff _ _ _).mp accepted)
  have roots := (DLDS.Flow.Kernel.rootsB_iff _ _).mp valid.2.2 x listed terminal
  obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ roots.1
  obtain ⟨t,wf,formula,dep⟩ := route_sound productionList d _ x r hr
  exact DLDS.Flow.GridCertificateSoundness.extracted_certificate_sound wf formula
    ((normalizeDep_eq_nil_iff _).mp (dep.trans (roots.2 r hr).1))

end DLDS.Compression.Output
