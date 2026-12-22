import DLDS.Compression.Ancestry.Transport
import DLDS.Compression.Rules.FanCone
import DLDS.Compression.SharingFamily.FamilyStructure.WalkImages
import DLDS.Compression.SharingFamily.FamilyStructure.PreservationFan

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.AuthorizedColourWalk
namespace DLDS.Compression.Ancestry

theorem chain_levels {d x y} (levels : _root_.DLDS.Flow.UnitLevels d) (chain : DLDS.Compression.Fan.Chain d x y) :
    y.LEVEL≤x.LEVEL := by
  induction chain with
  | refl => exact Nat.le_refl _
  | step e he tail ih => have edge := levels e he; omega

theorem fan_mapping (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (frame : DLDS.Compression.Fan.Presentation s.graph u v p) :
    EdgeMap s.graph (DLDS.Compression.Fan.applyPlan s u v p).graph (location u v) (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p) := by
  refine ⟨?_,fun e=>(DLDS.Compression.SharingFamily.Preservation.fan_endpoints u v p e).1,fun e=>(DLDS.Compression.SharingFamily.Preservation.fan_endpoints u v p e).2⟩
  intro e he
  let input : DLDS.Flow.ProductionFlow.Use Vertex := ⟨e.START,e.COLOUR,e.DEPENDENCY⟩
  have eq : input.edge id e.END=e := by cases e; rfl
  have incoming : input.edge id e.END∈Graph.neighborhood.incoming e.END s.graph := by
    rw [eq]; exact mem_incoming_of_mem_edges_end_eq e.END s.graph he rfl
  have moved := DLDS.Compression.Fan.mapped_use_member s.graph u v p frame e.END input incoming
  rw [DLDS.Compression.SharingFamily.Preservation.fan_use_edge,eq] at moved
  exact mem_incoming_mem_edges _ _ moved

theorem fan_avoiding {s u v p x word target}
    (mapping : EdgeMap s.graph (DLDS.Compression.Fan.applyPlan s u v p).graph (location u v) (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p))
    (source : p.freshUse.START=v) (walk : Walk s.graph x word target)
    (avoid : ¬ DLDS.Compression.Fan.Chain s.graph x v) :
    Walk (DLDS.Compression.Fan.applyPlan s u v p).graph (location u v x) word (location u v target) := by
  induction walk with
  | nil => exact .nil _
  | @cons e word target he walk ih =>
    have different : e≠p.freshUse := by
      intro eq
      apply avoid
      rw [eq,source]
      exact .refl _
    have tail := ih (fun h=>avoid (.step e he h))
    have result := Walk.cons (mapping.member e he) (by simpa only [mapping.finish] using tail)
    simpa only [mapping.start,DLDS.Compression.SharingFamily.Preservation.fanEdge,beq_eq_false_iff_ne.mpr different,ite_false,
      _root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction] using result

/-- The pre-recolouring candidate itself has realized records. The input
cone check excludes paths through the changed fresh use for kept records. -/
theorem fan_realized (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (before : Realized s.graph) (levels : _root_.DLDS.Flow.UnitLevels s.graph)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) : Realized (DLDS.Compression.Fan.applyPlan s u v p).graph := by
  have frame := DLDS.Compression.Fan.plan_presentation s u v p matched
  have checks := DLDS.Compression.Fan.plan_checks s u v p matched
  have mapping := fan_mapping s u v p frame
  have fresh : p.freshUse∈s.graph.EDGES ∧ p.freshUse.START=v := by
    apply (DLDS.Compression.Fan.outgoing_member _ _ _).mp
    rw [frame.fresh]; simp
  have lev := levels p.freshUse fresh.1
  rw [fresh.2] at lev
  have below : ¬ DLDS.Compression.Fan.Chain s.graph p.freshUse.END v := by
    intro h; have bound := chain_levels levels h; omega
  intro b hb
  simp only [DLDS.Compression.Fan.applyPlan,DLDS.Compression.Fan.graph,List.mem_eraseDups,List.mem_map,DLDS.Compression.Fan.records,List.mem_append] at hb
  obtain ⟨a,(kept|moved)|updated,rfl⟩ := hb
  · have ha := List.mem_filter.mp kept
    have avoid : ¬ DLDS.Compression.Fan.Chain s.graph a.END v := by
      intro reaches
      have same := DLDS.Compression.Fan.no_transit_ancestry s v checks.2.2.2.1 a ha.1 reaches
      simpa [same] using ha.2
    exact fan_avoiding mapping fresh.2 (before a ha.1) avoid
  · obtain ⟨prior,ho,rfl⟩ := moved
    have member := (List.mem_filter.mp ho).1
    have endpoint : prior.END=v := by simpa using (List.mem_filter.mp ho).2
    have nonempty := checks.2.2.2.2.1 prior ho
    cases wordsEq : prior.COLOURS with
    | nil => exact False.elim (nonempty wordsEq)
    | cons c rest =>
      have walk := before prior member
      rw [endpoint,wordsEq] at walk
      obtain ⟨e,he,start,_,tail⟩ := DLDS.Compression.SharingFamily.WalkImages.walk_cons_view walk rfl
      have eq : e=p.freshUse := by
        have member := (DLDS.Compression.Fan.outgoing_member _ _ _).mpr ⟨he,start⟩
        rw [frame.fresh] at member
        exact List.mem_singleton.mp member
      subst e
      have updatedTail := fan_avoiding mapping fresh.2 tail below
      have result := Walk.cons (mapping.member p.freshUse fresh.1)
        (by simpa only [mapping.finish] using updatedTail)
      simpa [DLDS.Compression.Contraction.mapAncestor,wordsEq,DLDS.Compression.SharingFamily.Preservation.fanEdge,fresh.2,location] using result
  · have eq : a=path p.freshUse.END v [p.channel] := List.mem_singleton.mp updated
    subst a
    have result := Walk.cons (mapping.member p.freshUse fresh.1) (Walk.nil (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p p.freshUse).END)
    simpa [DLDS.Compression.Contraction.mapAncestor,DLDS.Compression.SharingFamily.Preservation.fanEdge,fresh.2,location] using result

theorem fan_supported (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (before : Realized s.graph) (levels : _root_.DLDS.Flow.UnitLevels s.graph)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (selected : Deduction) :
    DLDS.Compression.JointRecolour.supportedB (DLDS.Compression.Fan.applyPlan s u v p).graph selected=true :=
  (DLDS.Compression.SharingFamily.WalkImages.supported_iff _ _).mpr (fan_realized s u v p before levels matched)

theorem recolour_realized (s : State) (selected : Deduction) :
    Realized (DLDS.Compression.JointRecolour.apply s selected).graph := by
  intro a ha
  simp only [DLDS.Compression.JointRecolour.apply,DLDS.Compression.JointRecolour.graph,List.mem_eraseDups,
    DLDS.Compression.JointRecolour.records,List.mem_flatMap,List.mem_map] at ha
  obtain ⟨prior,_,word,hw,rfl⟩ := ha
  exact DLDS.Compression.JointRecolour.image_walk s.graph selected prior.END prior.COLOURS prior.START word hw

end DLDS.Compression.Ancestry
