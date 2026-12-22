import DLDS.Compression.SharingFamily.MUEPhase.Derived.Paths
import DLDS.Compression.SharingFamily.MUEPhase.PositiveColours

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

theorem fan_common_geometry (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (common : Deduction) (rest : List Deduction)
    (head : p.common=common::rest) :
    common∈s.graph.EDGES ∧ common.START=u ∧ common.END=p.freshUse.END ∧
    p.channel=common.COLOUR ∧ p.label=common.DEPENDENCY ∧
    p.freshUse∈s.graph.EDGES ∧ p.freshUse.START=v := by
  have presentation := DLDS.Compression.Fan.plan_presentation s u v p matched
  have member : common∈p.common := by rw [head]; simp
  rw [presentation.groups] at member
  have prior := List.mem_filter.mp member
  have edge := (DLDS.Compression.Fan.outgoing_member _ _ _).mp (presentation.prior ▸ prior.1)
  have fresh : p.freshUse∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph v := by rw [presentation.fresh]; simp
  exact ⟨edge.1,edge.2,by simpa using prior.2,by simpa [head] using presentation.channel,
    by simpa [head] using presentation.label,(DLDS.Compression.Fan.outgoing_member _ _ _).mp fresh⟩

theorem fan_common_edge_eq {k} (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (different : u≠v)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (common : Deduction) (rest : List Deduction)
    (head : p.common=common::rest) (positive : 0<common.COLOUR) (unique : PositiveUnique s.graph)
    (e : Deduction) (member : e∈s.graph.EDGES) (away : e.START≠v) :
    DLDS.Compression.SharingFamily.Preservation.fanEdge u v p e=_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common ↔ e=common := by
  have geo := fan_common_geometry s u v p matched common rest head
  have ne : e≠p.freshUse := by intro eq; exact away (eq ▸ geo.2.2.2.2.2.2)
  rw [DLDS.Compression.SharingFamily.Preservation.fanEdge,beq_eq_false_iff_ne.mpr ne,if_neg Bool.false_ne_true]
  constructor
  · intro eq
    have starts : location u v e.START=location u v common.START := congrArg Deduction.START eq
    have colours : e.COLOUR=common.COLOUR := by
      have h := congrArg Deduction.COLOUR eq
      exact h
    have original := location_injective_without_right s.graph u v e.START common.START frame.numbers
      (frame.incidence.attached e member).1 (frame.incidence.attached common geo.1).1
      away (by simpa only [geo.2.1] using different) starts
    exact unique e member common geo.1 original colours (by omega)
  · rintro rfl; rfl

theorem fan_recolour_edge_colour {k} (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (different : u≠v)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (common : Deduction) (rest : List Deduction)
    (head : p.common=common::rest) (positive : 0<common.COLOUR) (unique : PositiveUnique s.graph)
    (e : Deduction) (member : e∈s.graph.EDGES) (away : e.START≠v) :
    (DLDS.Compression.JointRecolour.edgeMap (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common)
      (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p e)).COLOUR=(DLDS.Compression.JointRecolour.edgeMap common e).COLOUR := by
  have equivalence := fan_common_edge_eq s u v p frame hu different matched common rest head positive unique e member away
  have geo := fan_common_geometry s u v p matched common rest head
  have ne : e≠p.freshUse := by intro eq; exact away (eq ▸ geo.2.2.2.2.2.2)
  by_cases selected : e=common
  · have next := equivalence.mpr selected
    subst e
    simp only [DLDS.Compression.JointRecolour.edgeMap,beq_iff_eq,next,ite_true]
  · have next := mt equivalence.mp selected
    simp only [DLDS.Compression.JointRecolour.edgeMap,beq_iff_eq,next,selected,ite_false]
    simp only [DLDS.Compression.SharingFamily.Preservation.fanEdge,beq_eq_false_iff_ne.mpr ne,Bool.false_eq_true,ite_false,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction]

theorem recolour_images_avoiding {d target f change selected next forbidden x word anchor out}
    (mapping : EdgeMap d target f change)
    (colours : ∀e∈d.EDGES,e.START≠forbidden → (change e).COLOUR=e.COLOUR)
    (images : ∀e∈d.EDGES,e.START≠forbidden →
      (DLDS.Compression.JointRecolour.edgeMap next (change e)).COLOUR=(DLDS.Compression.JointRecolour.edgeMap selected e).COLOUR)
    (avoid : ¬DLDS.Compression.Fan.Chain d x forbidden)
    (member : out∈DLDS.Compression.JointRecolour.images d selected x word anchor) :
    out∈DLDS.Compression.JointRecolour.images target next (f x) word (f anchor) := by
  induction word generalizing x out with
  | nil =>
    simp only [DLDS.Compression.JointRecolour.images] at member ⊢
    split at member
    · rename_i same
      have eq : x=anchor := eq_of_beq same
      simpa [eq] using member
    · contradiction
  | cons c tail ih =>
    simp only [DLDS.Compression.JointRecolour.images,List.mem_flatMap,List.mem_map,List.mem_filter] at member ⊢
    obtain ⟨e,⟨he,checks⟩,w,hw,rfl⟩ := member
    have source : e.START=x := eq_of_beq (DLDS.Compression.SharingFamily.Preservation.and_true.mp checks).1
    have colour : e.COLOUR=c := eq_of_beq (DLDS.Compression.SharingFamily.Preservation.and_true.mp checks).2
    have away : e.START≠forbidden := by intro eq; apply avoid; rw [←source,eq]; exact .refl _
    have tailAvoid : ¬DLDS.Compression.Fan.Chain d e.END forbidden := by intro h; apply avoid; rw [←source]; exact .step e he h
    refine ⟨change e,⟨mapping.member e he,?_⟩,w,?_,?_⟩
    · simp [mapping.start,source,colours e he away,colour]
    · simpa only [mapping.finish] using ih tailAvoid hw
    · rw [images e he away]

end DLDS.Compression.Ancestry.Uniform
