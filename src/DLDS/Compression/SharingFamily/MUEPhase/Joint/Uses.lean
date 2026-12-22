import DLDS.Compression.SharingFamily.MUEPhase.Joint.Geometry

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

abbrev jointUse (u v : Vertex) (p : DLDS.Compression.Fan.Plan) (common : Deduction) (x : Vertex) (input : Use Vertex) : Use Vertex :=
  DLDS.Compression.JointRecolour.useMap (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common)
    (location u v x) (DLDS.Compression.Fan.useMap u v p x input)


theorem joint_use_edge (u v : Vertex) (p : DLDS.Compression.Fan.Plan) (common : Deduction) (x : Vertex) (input : Use Vertex) :
    (jointUse u v p common x input).edge id (location u v x)=
      DLDS.Compression.JointRecolour.edgeMap (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common)
        (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p (input.edge id x)) := by
  rw [jointUse,DLDS.Compression.JointRecolour.use_edge,DLDS.Compression.SharingFamily.Preservation.fan_use_edge]

theorem joint_use_compare {k} (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (different : u≠v)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (common : Deduction) (rest : List Deduction)
    (head : p.common=common::rest) (positive : 0<common.COLOUR) (unique : PositiveUnique s.graph)
    (freshZero : p.freshUse.COLOUR=0) (x : Vertex) (input : Use Vertex)
    (member : input.edge id x∈s.graph.EDGES) :
    (jointUse u v p common x input).colour=(DLDS.Compression.JointRecolour.useMap common x input).colour ∧
    ((jointUse u v p common x input).label=[] ∨
      (jointUse u v p common x input).label=(DLDS.Compression.JointRecolour.useMap common x input).label) := by
  have geo := fan_common_geometry s u v p matched common rest head
  have pair := DLDS.Compression.Fan.plan_pair s u v p matched
  have presentation := DLDS.Compression.Fan.plan_presentation s u v p matched
  have updatedEdge := joint_use_edge u v p common x input
  have priorEdge := DLDS.Compression.JointRecolour.use_edge common x input
  have updatedColour := congrArg Deduction.COLOUR updatedEdge
  have priorColour := congrArg Deduction.COLOUR priorEdge
  have updatedLabel := congrArg Deduction.DEPENDENCY updatedEdge
  have priorLabel := congrArg Deduction.DEPENDENCY priorEdge
  change (jointUse u v p common x input).colour=_ at updatedColour
  change (DLDS.Compression.JointRecolour.useMap common x input).colour=_ at priorColour
  change (jointUse u v p common x input).label=_ at updatedLabel
  change (DLDS.Compression.JointRecolour.useMap common x input).label=_ at priorLabel
  rw [updatedColour,priorColour,updatedLabel,priorLabel]
  by_cases fresh : input.edge id x=p.freshUse
  · have ne : p.freshUse≠common := by
      intro eq
      exact different (geo.2.1.symm.trans ((congrArg Deduction.START eq).symm.trans geo.2.2.2.2.2.2))
    have mapped : DLDS.Compression.SharingFamily.Preservation.fanEdge u v p p.freshUse=
        _root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common := by
      simp [DLDS.Compression.SharingFamily.Preservation.fanEdge,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,geo.2.1,geo.2.2.1,
        geo.2.2.2.1,geo.2.2.2.2.1,geo.2.2.2.2.2.2,location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]
    rw [fresh,mapped]
    simp [DLDS.Compression.JointRecolour.edgeMap,ne,freshZero]
  · have away : (input.edge id x).START≠v := by
      intro source
      have mem := (DLDS.Compression.Fan.outgoing_member _ _ _).mpr ⟨member,source⟩
      rw [presentation.fresh] at mem
      exact fresh (List.mem_singleton.mp mem)
    refine ⟨fan_recolour_edge_colour s u v p frame hu different matched common rest head positive unique _ member away,Or.inr ?_⟩
    have equivalence := fan_common_edge_eq s u v p frame hu different matched common rest head positive unique _ member away
    by_cases selected : input.edge id x=common
    · have next := equivalence.mpr selected
      rw [next,selected]
      simp only [DLDS.Compression.JointRecolour.edgeMap,beq_self_eq_true,ite_true]
    · have next := mt equivalence.mp selected
      simp only [DLDS.Compression.JointRecolour.edgeMap,beq_iff_eq,next,selected,ite_false]
      simp only [DLDS.Compression.SharingFamily.Preservation.fanEdge,beq_eq_false_iff_ne.mpr fresh,Bool.false_eq_true,ite_false,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction]

end DLDS.Compression.Ancestry.Uniform
