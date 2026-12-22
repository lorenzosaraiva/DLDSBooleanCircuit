import DLDS.Compression.SharingFamily.CombinedRoutesComplete

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.Compact
open DLDS.Flow.PastErasure

theorem derived_shape (d : Graph) (unique : NumberUnique d) (support : GraphSupported d)
    (v : Vertex) (hv : v ∈ d.NODES) :
    DLDS.Flow.derivedShapeB (graph d) (vertex v) = DLDS.Flow.derivedShapeB d v := by
  simp only [DLDS.Flow.derivedShapeB,vertex_formula,incoming d unique support v hv,
    predecessors d unique support v hv,pairs d unique support v hv,
    List.isEmpty_map,List.length_map,List.all_map]
  cases Graph.neighborhood.incoming v d with
  | nil => cases v.FORMULA <;> rfl
  | cons e es => cases es <;> cases v.FORMULA <;> rfl

theorem mixed_domain (d : Graph) (unique : NumberUnique d) (support : GraphSupported d) :
    _root_.DLDS.Flow.wellFormedB (graph d) = _root_.DLDS.Flow.wellFormedB d := by
  have attached : (d.EDGES.all fun e => d.NODES.contains e.START && d.NODES.contains e.END) = true := by
    simpa only [List.all_eq_true,Bool.and_eq_true,List.contains_iff_mem] using support.1
  have attached' : ((graph d).EDGES.all fun e =>
      (graph d).NODES.contains e.START && (graph d).NODES.contains e.END) = true := by
    simp only [graph,List.all_map,Function.comp_def,List.all_eq_true,Bool.and_eq_true,List.contains_iff_mem]
    intro e he
    exact ⟨vertex_mem d e.START (support.1 e he).1,vertex_mem d e.END (support.1 e he).2⟩
  unfold _root_.DLDS.Flow.wellFormedB
  rw [attached,attached']
  change (((d.EDGES.map deduction).all _) && true && ((d.NODES.map vertex).all _)) = _
  simp only [List.all_map,Function.comp_def]
  congr 1
  apply all_congr_on
  intro v hv
  rw [incoming d unique support v hv,outgoing d unique support v hv,
    shape_elim d unique support v hv,shape_intro d unique support v hv,
    shape_multi d unique support v hv,derived_shape d unique support v hv]
  simp only [List.isEmpty_map,vertex_hyp]

end DLDS.Flow.Compact

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.Compact

def records (d : Graph) : Graph := {d with PATHS := d.PATHS.eraseDups}

theorem records_authorized (d : Graph) (v : Vertex) (p : DLDS.Flow.ProductionRows.Production) :
    DLDS.Flow.ProductionRows.authorizedB (records d) v p = DLDS.Flow.ProductionRows.authorizedB d v p := by
  have seeds : ∀ s, DLDS.Flow.ProductionRows.seedBoundB (records d) v s = DLDS.Flow.ProductionRows.seedBoundB d v s := by
    intro s
    cases s with
    | plain => rfl
    | addressed start word =>
      apply Bool.eq_iff_iff.mpr
      simp only [DLDS.Flow.ProductionRows.seedBoundB,records,List.contains_iff_mem,List.mem_eraseDups]
  simp only [DLDS.Flow.ProductionRows.authorizedB,funext seeds]
  rfl

theorem records_step (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (v : Vertex) : DLDS.Flow.ProductionRows.step productionList (records d) prior v = DLDS.Flow.ProductionRows.step productionList d prior v := by
  simp only [DLDS.Flow.ProductionRows.step,DLDS.Flow.ProductionRows.contribution,records_authorized]

theorem records_evaluate (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) : ∀ fuel v,
    DLDS.Flow.ProductionRows.evaluate productionList (records d) fuel v = DLDS.Flow.ProductionRows.evaluate productionList d fuel v := by
  intro fuel
  induction fuel with
  | zero => intro v; rfl
  | succ n ih =>
    intro v
    change DLDS.Flow.ProductionRows.step productionList (records d) (DLDS.Flow.ProductionRows.evaluate productionList (records d) n) v =
      DLDS.Flow.ProductionRows.step productionList d (DLDS.Flow.ProductionRows.evaluate productionList d n) v
    rw [records_step,funext ih]


end DLDS.Flow.Compact

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Flow.Compact
open DLDS.Flow.PastErasure

theorem hc_unique (k : Nat) : NumberUnique (DLDS.Compression.Output.execute k).state.graph :=
  List.inj_on_of_nodup_map (DLDS.Compression.Output.execute_frame k).numbers

theorem hc_anchored (k : Nat) : DLDS.Compression.Ancestry.Uniform.Anchored (DLDS.Compression.Output.execute k).state.graph :=
  DLDS.Compression.Ancestry.AncestrySchedule.trace_anchored (DLDS.Compression.Output.execute_phases k).1
    (DLDS.Compression.Ancestry.AncestrySchedule.trace_anchored (DLDS.Compression.Ancestry.AncestrySchedule.mue_output k).1 (DLDS.Compression.Ancestry.AncestrySchedule.initial_anchored k))

theorem walk_source {d : Graph} {source target : Vertex} {word : ColourPath}
    (attached : ∀ e ∈ d.EDGES, e.START ∈ d.NODES ∧ e.END ∈ d.NODES)
    (walk : DLDS.Flow.AuthorizedColourWalk.Walk d source word target) (listed : target ∈ d.NODES) :
    source ∈ d.NODES := by
  cases walk with
  | nil => exact listed
  | cons edge tail => exact (attached _ edge).1

theorem hc_supported (k : Nat) : GraphSupported (DLDS.Compression.Output.execute k).state.graph := by
  have frame := DLDS.Compression.Output.execute_frame k
  refine ⟨frame.incidence.attached,?_⟩
  intro a ha
  obtain ⟨e,he,endEq⟩ := hc_anchored k a ha
  have start : a.START ∈ (DLDS.Compression.Output.execute k).state.graph.NODES := by
    rw [← endEq]; exact (frame.incidence.attached e he).2
  refine ⟨start,?_⟩
  exact walk_source frame.incidence.attached (frame.realized a ha) start

theorem productionList_supported (s : State) (support : GraphSupported s.graph)
    (auth : DLDS.Compression.SharingActions.authorized s = true) : ProductionsSupported s.graph s.productionList := by
  intro e he
  have parts := DLDS.Compression.SharingFamily.Preservation.and_true.mp (List.all_eq_true.mp auth e he)
  have listed : e.1 ∈ s.graph.NODES := by simpa using parts.1
  have permitted := parts.2
  simp only [DLDS.Flow.ProductionRows.authorizedB,Bool.and_eq_true,List.all_eq_true,decide_eq_true_eq] at permitted
  refine ⟨listed,?_,?_⟩
  · intro u hu
    have edge := mem_incoming_mem_edges e.1 s.graph (permitted.1.2 u hu)
    exact (support.1 _ edge).1
  · intro start word hs
    have record : path start e.1 word ∈ s.graph.PATHS := by
      simpa only [DLDS.Flow.ProductionRows.seedBoundB,List.contains_iff_mem] using permitted.2 _ hs
    exact (support.2 _ record).1

theorem hc_productionList_supported (k : Nat) :
    ProductionsSupported (DLDS.Compression.Output.execute k).state.graph (DLDS.Compression.Output.execute k).state.productionList :=
  productionList_supported _ (hc_supported k) (DLDS.Compression.Output.execute_frame k).incidence.authorized

end DLDS.Flow.Compact

end
