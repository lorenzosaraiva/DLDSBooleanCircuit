import DLDS.Compression.SharingFamily.MUEPhase.Joint.Geometry
import DLDS.Compression.SharingFamily.MUEPhase.PositiveTrace
import DLDS.Compression.SharingFamily.MUEPhase.Recolour.Fan
import DLDS.Compression.SharingFamily.Uniform.Zero.Fan

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

abbrev jointState (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan) (common : Deduction) : State :=
  DLDS.Compression.JointRecolour.apply (DLDS.Compression.Fan.applyPlan s u v p)
    (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common)

theorem joint_kept_record {k} (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (different : u≠v)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (common : Deduction) (rest : List Deduction)
    (head : p.common=common::rest) (positive : 0<common.COLOUR)
    (unique : PositiveUnique s.graph) (above : AboveUnique s.graph common.START.LEVEL)
    (a : Ancestral) (member : a∈s.graph.PATHS) (away : a.END≠v) :
    path (location u v a.START) (location u v a.END)
      (recolourWord s.graph common a.END a.COLOURS)∈(jointState s u v p common).graph.PATHS := by
  have geo := fan_common_geometry s u v p matched common rest head
  have presentation := DLDS.Compression.Fan.plan_presentation s u v p matched
  have mapping := fan_mapping s u v p presentation
  have checks := DLDS.Compression.Fan.plan_checks s u v p matched
  have avoid : ¬DLDS.Compression.Fan.Chain s.graph a.END v := by
    intro chain
    exact away (DLDS.Compression.Fan.no_transit_ancestry s v checks.2.2.2.1 a member chain)
  obtain ⟨out,ho⟩ := DLDS.Compression.JointRecolour.walk_has_image s.graph common (frame.realized a member)
  have eq := recolour_image_word s.graph common frame.levels positive geo.1 unique above _ _ _ _ ho
  have colours (e : Deduction) (he : e∈s.graph.EDGES) (hv : e.START≠v) :
      (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p e).COLOUR=e.COLOUR := by
    have ne : e≠p.freshUse := by intro eq; exact hv (eq ▸ geo.2.2.2.2.2.2)
    simp [DLDS.Compression.SharingFamily.Preservation.fanEdge,ne,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction]
  have images := recolour_images_avoiding mapping colours
    (fan_recolour_edge_colour s u v p frame hu different matched common rest head positive unique) avoid ho
  have kept : DLDS.Compression.Contraction.mapAncestor u v (DLDS.Compression.Contraction.replacement u v) a∈(DLDS.Compression.Fan.applyPlan s u v p).graph.PATHS := by
    apply List.mem_eraseDups.mpr
    apply List.mem_map.mpr
    refine ⟨a,?_,rfl⟩
    exact List.mem_append.mpr (Or.inl (List.mem_append.mpr (Or.inl (List.mem_filter.mpr ⟨member,by simp [away]⟩))))
  apply List.mem_eraseDups.mpr
  apply List.mem_flatMap.mpr
  refine ⟨_,kept,List.mem_map.mpr ⟨out,images,?_⟩⟩
  simp only [DLDS.Compression.Contraction.mapAncestor,eq]
  rfl

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_joint_fresh_record {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (common : Deduction) (tail : List Deduction)
    (hc : p.common=common::tail) (positive : 0<common.COLOUR)
    (a : Ancestral) (member : a∈s.graph.PATHS) (endpoint : a.END=v) :
    path (location u v a.START) (location u v a.END)
      (recolourWord s.graph common a.END a.COLOURS)∈(jointState s u v p common).graph.PATHS := by
  have frame := trace_frame trace (initial_frame k)
  have geo := fan_common_geometry s u v p matched common tail hc
  have pair := DLDS.Compression.Fan.plan_pair s u v p matched
  have different := (DLDS.Compression.Fan.plan_checks s u v p matched).1
  have arrival : a∈_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph v := List.mem_filter.mpr ⟨member,by simp [endpoint]⟩
  have heads := fan_arrival_heads s u v p matched a arrival
  have priorWord : recolourWord s.graph common a.END a.COLOURS=a.COLOURS := by
    rw [endpoint]
    cases words : a.COLOURS with
    | nil => rfl
    | cons c w => simp [recolourWord,geo.2.1,←pair.1,Ne.symm different]
  let selected := _root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common
  have selectedLevel : selected.START.LEVEL=u.LEVEL := by
    simp [selected,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,geo.2.1,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement]
  have selectedEdge : selected∈(DLDS.Compression.Fan.applyPlan s u v p).graph.EDGES := by
    have mapped := (fan_mapping s u v p (DLDS.Compression.Fan.plan_presentation s u v p matched)).member common geo.1
    have ne : common≠p.freshUse := by intro eq; exact different (geo.2.1.symm.trans ((congrArg Deduction.START eq).trans geo.2.2.2.2.2.2))
    simpa only [DLDS.Compression.SharingFamily.Preservation.fanEdge,beq_eq_false_iff_ne.mpr ne,Bool.false_eq_true,ite_false] using mapped
  have moved : DLDS.Compression.Contraction.mapAncestor u v (DLDS.Compression.Contraction.replacement u v)
      (path a.START v (p.channel::a.COLOURS.tail))∈(DLDS.Compression.Fan.applyPlan s u v p).graph.PATHS := by
    apply List.mem_eraseDups.mpr
    apply List.mem_map.mpr
    refine ⟨_,List.mem_append.mpr (Or.inl (List.mem_append.mpr (Or.inr (List.mem_map.mpr ⟨a,arrival,rfl⟩)))),rfl⟩
  have result := recolour_record_word (DLDS.Compression.Fan.applyPlan s u v p).graph selected
    (DLDS.Compression.SharingFamily.Prefix.fan_levels s u v p matched pair.1 frame.levels) positive selectedEdge
    (mue_fan_positive_unique trace head p matched) (selectedLevel ▸ mue_fan_above_unique trace head p matched)
    (fan_realized s u v p frame.realized frame.levels matched) _ moved
  have wordEq : recolourWord (DLDS.Compression.Fan.applyPlan s u v p).graph selected (location u v v)
      (p.channel::a.COLOURS.tail)=a.COLOURS := by
    rw [←head_zero_cons a.COLOURS heads]
    simp [recolourWord,selected,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,
      geo.2.1,geo.2.2.2.1,DLDS.Compression.Contraction.replacement]
  change path (location u v a.START) (location u v v)
    (recolourWord (DLDS.Compression.Fan.applyPlan s u v p).graph selected (location u v v)
      (p.channel::a.COLOURS.tail))∈(jointState s u v p common).graph.PATHS at result
  rw [wordEq] at result
  rw [priorWord,endpoint]
  exact result

theorem mue_joint_record {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (common : Deduction) (tail : List Deduction)
    (hc : p.common=common::tail) (positive : 0<common.COLOUR)
    (a : Ancestral) (member : a∈s.graph.PATHS) :
    path (location u v a.START) (location u v a.END)
      (recolourWord s.graph common a.END a.COLOURS)∈(jointState s u v p common).graph.PATHS := by
  by_cases endpoint : a.END=v
  · exact mue_joint_fresh_record trace head p matched common tail hc positive a member endpoint
  · have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
    have geo := fan_common_geometry s u v p matched common tail hc
    exact joint_kept_record s u v p (trace_frame trace (initial_frame k)) pair.1 pair.2.2.1
      matched common tail hc positive (mue_positive_unique trace)
      (geo.2.1 ▸ mue_above_unique trace head) a member endpoint

end DLDS.Compression.Ancestry.AncestrySchedule
