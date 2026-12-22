import DLDS.Compression.SharingFamily.MUEPhase.Joint.Policy
import DLDS.Compression.SharingFamily.MUEPhase.Joint.Seeds
import DLDS.Compression.SharingFamily.MUEPhase.Joint.Uses
import DLDS.Compression.SharingFamily.MUEPhase.Recolour.Cross
import DLDS.Compression.SharingFamily.Uniform.ConeLive
import DLDS.Compression.SharingFamily.Uniform.MDE.Routes
import DLDS.Compression.SharingFamily.Uniform.Zero.Delivery
import DLDS.Compression.SharingFamily.Uniform.Zero.Recolour

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_positive_joint_routes {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (common : Deduction) (commons : List Deduction)
    (hc : p.common=common::commons) (positive : 0<common.COLOUR) :
    ∀fuel x,x∈s.graph.NODES → ∀r∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel x,
      ∃out∈DLDS.Flow.SeedFirstProduction.evaluate (jointState s u v p common).productionList
        (jointState s u v p common).graph fuel (location u v x),
        ZeroVariant (x=u ∨ x=v) (r.1,recolourWord s.graph common x r.2) out := by
  have frame := trace_frame trace (initial_frame k)
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have geo := fan_common_geometry s u v p matched common commons hc
  have presentation := DLDS.Compression.Fan.plan_presentation s u v p matched
  have unique := mue_positive_unique trace
  have above : AboveUnique s.graph common.START.LEVEL := geo.2.1 ▸ mue_above_unique trace head
  have seeds := trace_addresses trace (initial_addresses k)
  have raw : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES := by
    have found := member
    simp only [pending,List.mem_mergeSort,List.mem_filter] at found
    exact found.1
  have fresh := (trace_selection trace (initial_frame k) (initial_selection k).1 (initial_selection k).2).1 u v raw
  have ordinary := (mue_trace_ports trace (initial_ports k) v pair.2.1 fresh).1 p.freshUse geo.2.2.2.2.2.1 geo.2.2.2.2.2.2
  have uses := joint_use_compare s u v p frame pair.1 pair.2.2.1 matched common commons hc positive unique ordinary.1
  have updatedSelected (x : Vertex) (q : Production) (selected : Selected s.productionList s.graph x q) :=
    recolour_selected (DLDS.Compression.Fan.applyPlan s u v p)
      (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common) (location u v x) _
      (DLDS.Compression.Fan.mapped_selected s u v x p presentation pair.2.2.2.2 q selected)
  have delivery (x : Vertex) (hx : x∈s.graph.NODES) (e next z newz : Bool)
      (weak : next=true → e=true) (emptyZero : e=true → z=true) (zeroKept : z=true → newz=true)
      (tail w : ColourPath) (prior : w∈DLDS.Flow.SeedFirstProduction.words e z tail (addresses s.graph x)) :
      ∃out∈DLDS.Flow.SeedFirstProduction.words next newz (recolourWord s.graph common x tail)
        (addresses (jointState s u v p common).graph (location u v x)),
        out=recolourWord s.graph common x w ∨ (x=u ∨ x=v) ∧ recolourWord s.graph common x w=[] ∧ out=[0] := by
    apply transformed_words_delivery (x=u ∨ x=v) (recolourWord s.graph common x) rfl _ _ _
      (mue_joint_seed_extension trace head p matched common commons hc positive x) _
      (mue_joint_zero_seed trace head p matched common commons hc positive x) e next z newz weak emptyZero zeroKept tail w prior
    · intro word eq
      have lengths := congrArg List.length eq
      rw [recolour_word_length] at lengths
      exact List.length_eq_zero_iff.mp lengths
    · intro away
      exact joint_addresses_away s u v x p common frame pair.1 hx pair.2.2.1 pair.2.2.2.2
        (fun eq=>away (Or.inl eq)) (fun eq=>away (Or.inr eq)) matched
  intro fuel
  induction fuel with
  | zero => intro x hx r member; contradiction
  | succ fuel ih =>
    intro x hx r member
    cases (DLDS.Flow.local_iff _ _ _ _ _).mp member with
    | hyp selected hs =>
      rename_i ss seed
      have bound := List.all_eq_true.mp (DLDS.Compression.SharingFamily.Preservation.and_true.mp selected.2).2 seed hs
      let mapped : Seed Vertex := match seed with
        | .plain => .plain
        | .addressed start word => .addressed (location u v start) (recolourWord s.graph common x word)
      have updatedMember : mapped∈.plain::addresses (jointState s u v p common).graph (location u v x) := by
        cases seed with
        | plain => simp [mapped]
        | addressed start word =>
          have record : path start x word∈s.graph.PATHS := by simpa [authorizedB,seedBoundB] using bound
          have moved := mue_joint_record trace head p matched common commons hc positive _ record
          apply List.mem_cons_of_mem
          exact List.mem_map.mpr ⟨_,List.mem_filter.mpr ⟨moved,by simp⟩,rfl⟩
      refine ⟨(_root_.DLDS.Flow.normalizeDep [x.FORMULA],recolourWord s.graph common x seed.word),?_,zero_variant_refl _ _⟩
      apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
      have result := DLDS.Flow.Local.hyp
        (prior:=DLDS.Flow.SeedFirstProduction.evaluate (jointState s u v p common).productionList (jointState s u v p common).graph fuel)
        (updatedSelected x _ selected) updatedMember
      cases seed <;> simpa only [mapped,Seed.word,DLDS.Compression.JointRecolour.production,DLDS.Compression.Fan.production,
        location_formula u v pair.2.2.2.2,recolourWord] using result
    | intro selected input crossed word =>
      rename_i a inputUse ss r tailWord w
      have edge := selected_edge selected inputUse (by simp [Rule.inputs])
      have listed := selected_input_listed s frame.incidence x _ selected inputUse (by simp [Rule.inputs])
      obtain ⟨updated,hn,variant⟩ := ih inputUse.port listed r input
      have firstCross := recolour_cross s.graph common frame.levels positive geo.1 unique above x inputUse edge r tailWord crossed
      have compare := uses x inputUse edge
      have updatedCross := zero_variant_cross (DLDS.Compression.JointRecolour.useMap common x inputUse)
        (jointUse u v p common x inputUse) compare.1 compare.2 _ updated _ variant firstCross
      have seedEq : ss=addresses s.graph x := seeds _ selected.1
      have weak : updated.2.isEmpty=true → r.2.isEmpty=true := by
        intro empty
        simpa only [recolour_word_empty] using zero_variant_empty variant empty
      have emptyZero : r.2.isEmpty=true → (inputUse.colour==0)=true := by
        intro empty; simpa using empty_cross_colour inputUse r tailWord crossed empty
      have zeroKept : (inputUse.colour==0)=true → ((jointUse u v p common x inputUse).colour==0)=true := by
        intro zero
        rw [compare.1]
        simpa using recolour_use_zero common x inputUse (eq_of_beq zero)
      obtain ⟨out,admitted,change⟩ := delivery x hx r.2.isEmpty updated.2.isEmpty (inputUse.colour==0)
        ((jointUse u v p common x inputUse).colour==0) weak emptyZero zeroKept tailWord w (seedEq ▸ word)
      refine ⟨(depRemove r.1 a,out),?_,⟨rfl,change⟩⟩
      apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
      have result := DLDS.Flow.Local.intro (updatedSelected x _ selected)
        (by simpa only [DLDS.Compression.JointRecolour.production,DLDS.Compression.Fan.production,_root_.DLDS.Compression.JointRecolour.use_port,DLDS.Compression.Fan.useMap_port] using hn)
        updatedCross (by simpa only [DLDS.Compression.JointRecolour.production,DLDS.Compression.Fan.production] using admitted)
      simpa only [variant.1] using result
    | elim selected major minor cm cn word =>
      rename_i m n ss rm rn tailWord w
      have em := selected_edge selected m (by simp [Rule.inputs])
      have en := selected_edge selected n (by simp [Rule.inputs])
      have lm := selected_input_listed s frame.incidence x _ selected m (by simp [Rule.inputs])
      have ln := selected_input_listed s frame.incidence x _ selected n (by simp [Rule.inputs])
      obtain ⟨updatedM,hm,vm⟩ := ih m.port lm rm major
      obtain ⟨updatedN,hn,vn⟩ := ih n.port ln rn minor
      have compareM := uses x m em
      have compareN := uses x n en
      have firstM := recolour_cross s.graph common frame.levels positive geo.1 unique above x m em rm tailWord cm
      have firstN := recolour_cross s.graph common frame.levels positive geo.1 unique above x n en rn tailWord cn
      have crossM := zero_variant_cross (DLDS.Compression.JointRecolour.useMap common x m) (jointUse u v p common x m)
        compareM.1 compareM.2 _ updatedM _ vm firstM
      have crossN := zero_variant_cross (DLDS.Compression.JointRecolour.useMap common x n) (jointUse u v p common x n)
        compareN.1 compareN.2 _ updatedN _ vn firstN
      have seedEq : ss=addresses s.graph x := seeds _ selected.1
      have weak : (updatedM.2.isEmpty && updatedN.2.isEmpty)=true → (rm.2.isEmpty && rn.2.isEmpty)=true := by
        intro empty
        exact DLDS.Compression.SharingFamily.Preservation.and_true.mpr ⟨by simpa only [recolour_word_empty] using zero_variant_empty vm (DLDS.Compression.SharingFamily.Preservation.and_true.mp empty).1,
          by simpa only [recolour_word_empty] using zero_variant_empty vn (DLDS.Compression.SharingFamily.Preservation.and_true.mp empty).2⟩
      have emptyZero : (rm.2.isEmpty && rn.2.isEmpty)=true → (m.colour==0 && n.colour==0)=true := by
        intro empty
        exact DLDS.Compression.SharingFamily.Preservation.and_true.mpr ⟨by simpa using empty_cross_colour m rm tailWord cm (DLDS.Compression.SharingFamily.Preservation.and_true.mp empty).1,
          by simpa using empty_cross_colour n rn tailWord cn (DLDS.Compression.SharingFamily.Preservation.and_true.mp empty).2⟩
      have zeroKept : (m.colour==0 && n.colour==0)=true →
          ((jointUse u v p common x m).colour==0 && (jointUse u v p common x n).colour==0)=true := by
        intro zero
        rw [compareM.1,compareN.1]
        exact DLDS.Compression.SharingFamily.Preservation.and_true.mpr ⟨by simpa using recolour_use_zero common x m (eq_of_beq (DLDS.Compression.SharingFamily.Preservation.and_true.mp zero).1),
          by simpa using recolour_use_zero common x n (eq_of_beq (DLDS.Compression.SharingFamily.Preservation.and_true.mp zero).2)⟩
      obtain ⟨out,admitted,change⟩ := delivery x hx (rm.2.isEmpty && rn.2.isEmpty) (updatedM.2.isEmpty && updatedN.2.isEmpty)
        (m.colour==0 && n.colour==0)
        ((jointUse u v p common x m).colour==0 && (jointUse u v p common x n).colour==0)
        weak emptyZero zeroKept tailWord w (seedEq ▸ word)
      refine ⟨(mergeDependencies rn.1 rm.1,out),?_,⟨rfl,change⟩⟩
      apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
      have result := DLDS.Flow.Local.elim (updatedSelected x _ selected)
        (by simpa only [DLDS.Compression.JointRecolour.production,DLDS.Compression.Fan.production,_root_.DLDS.Compression.JointRecolour.use_port,DLDS.Compression.Fan.useMap_port] using hm)
        (by simpa only [DLDS.Compression.JointRecolour.production,DLDS.Compression.Fan.production,_root_.DLDS.Compression.JointRecolour.use_port,DLDS.Compression.Fan.useMap_port] using hn)
        crossM crossN (by simpa only [DLDS.Compression.JointRecolour.production,DLDS.Compression.Fan.production] using admitted)
      simpa only [vm.1,vn.1] using result

end DLDS.Compression.Ancestry.AncestrySchedule
