import DLDS.Compression.SharingFamily.MUEPhase.Joint.Records

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

theorem joint_addresses_away {k} (s : State) (u v x : Vertex) (p : DLDS.Compression.Fan.Plan) (common : Deduction)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (hx : x∈s.graph.NODES)
    (different : u≠v) (same : u.FORMULA=v.FORMULA) (xu : x≠u) (xv : x≠v)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) :
    addresses (jointState s u v p common).graph (location u v x)≠[] → addresses s.graph x≠[] := by
  intro nonempty empty
  obtain ⟨seed,hs⟩ := List.exists_mem_of_ne_nil _ nonempty
  obtain ⟨a,ha,endpoint,_⟩ := (address_word_iff _ _ seed.word).mp (List.mem_map.mpr ⟨seed,hs,rfl⟩)
  obtain ⟨b,hb,hm⟩ := List.mem_flatMap.mp (List.mem_eraseDups.mp ha)
  obtain ⟨w,_,rfl⟩ := List.mem_map.mp hm
  change b.END=location u v x at endpoint
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp hb)
  change location u v prior.END=location u v x at endpoint
  have fresh := DLDS.Compression.ContractionAlgebra.replacement_not_prior s.graph u v frame.numbers hu
  have fixed := DLDS.Compression.SimpleFusion.endpoint_other u v x xu xv
  have ne : location u v x≠DLDS.Compression.Contraction.replacement u v := by rw [fixed]; intro eq; exact fresh (eq ▸ hx)
  have mapping := fan_collapse s u v p different same matched
  simp only [DLDS.Compression.Fan.records,List.mem_append,List.mem_map,List.mem_singleton] at ho
  rcases ho with (kept|⟨a,_,rfl⟩)|rfl
  · have endEq : prior.END=x := (mapping.fixed (by simpa [endpoint] using ne)).symm.trans (endpoint.trans fixed)
    have word := (address_word_iff s.graph x prior.COLOURS).mpr ⟨prior,(List.mem_filter.mp kept).1,endEq,rfl⟩
    simpa only [empty,List.map_nil,List.not_mem_nil] using word
  · exact ne (endpoint.symm.trans mapping.right)
  · exact ne (endpoint.symm.trans mapping.right)

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_joint_seed_extension {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (common : Deduction) (tail : List Deduction)
    (hc : p.common=common::tail) (positive : 0<common.COLOUR) (x : Vertex) (w : ColourPath)
    (member : w∈(addresses s.graph x).map Seed.word) :
    recolourWord s.graph common x w∈(addresses (jointState s u v p common).graph (location u v x)).map Seed.word := by
  obtain ⟨a,ha,endpoint,word⟩ := (address_word_iff _ _ _).mp member
  have moved := mue_joint_record trace head p matched common tail hc positive a ha
  exact (address_word_iff _ _ _).mpr ⟨_,moved,by change location u v a.END=location u v x; rw [endpoint],by simp only [endpoint,word]⟩

theorem mue_joint_zero_seed {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (common : Deduction) (tail : List Deduction)
    (hc : p.common=common::tail) (positive : 0<common.COLOUR) (x : Vertex) (chosen : x=u ∨ x=v) :
    [0]∈(addresses (jointState s u v p common).graph (location u v x)).map Seed.word := by
  have frame := trace_frame trace (initial_frame k)
  have geo := fan_common_geometry s u v p matched common tail hc
  have pair := DLDS.Compression.Fan.plan_pair s u v p matched
  have different := (DLDS.Compression.Fan.plan_checks s u v p matched).1
  let selected := _root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common
  have selectedLevel : selected.START.LEVEL=u.LEVEL := by
    simp [selected,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,geo.2.1,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement]
  have selectedEdge : selected∈(DLDS.Compression.Fan.applyPlan s u v p).graph.EDGES := by
    have mapped := (fan_mapping s u v p (DLDS.Compression.Fan.plan_presentation s u v p matched)).member common geo.1
    have ne : common≠p.freshUse := by intro eq; exact different (geo.2.1.symm.trans ((congrArg Deduction.START eq).trans geo.2.2.2.2.2.2))
    simpa only [DLDS.Compression.SharingFamily.Preservation.fanEdge,beq_eq_false_iff_ne.mpr ne,Bool.false_eq_true,ite_false] using mapped
  have words : [p.channel]∈(addresses (DLDS.Compression.Fan.applyPlan s u v p).graph (location u v v)).map Seed.word :=
    List.mem_map.mpr ⟨_,DLDS.Compression.Fan.record_empty_seed s.graph u v p,rfl⟩
  obtain ⟨a,ha,endpoint,word⟩ := (address_word_iff _ _ _).mp words
  have record := recolour_record_word (DLDS.Compression.Fan.applyPlan s u v p).graph selected
    (DLDS.Compression.SharingFamily.Prefix.fan_levels s u v p matched pair.1 frame.levels) positive selectedEdge
    (mue_fan_positive_unique trace head p matched) (selectedLevel ▸ mue_fan_above_unique trace head p matched)
    (fan_realized s u v p frame.realized frame.levels matched) a ha
  have wordEq : recolourWord (DLDS.Compression.Fan.applyPlan s u v p).graph selected a.END a.COLOURS=[0] := by
    rw [endpoint,word]
    simp [recolourWord,selected,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,
      geo.2.1,geo.2.2.2.1,DLDS.Compression.Contraction.replacement]
  apply (address_word_iff _ _ _).mpr
  refine ⟨_,record,?_,wordEq⟩
  change a.END=location u v x
  rw [endpoint]
  rcases chosen with rfl|rfl
  · simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]
  · rfl

end DLDS.Compression.Ancestry.AncestrySchedule
