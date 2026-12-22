import DLDS.Compression.SharingFamily.MUEPhase.Separate.Policy

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_separate_deduction_routes {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest)
    (p : DLDS.Compression.Contraction.Plan) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (separate : p.edgeCase=false) (child : Frame k (deduction s u v p)) :
    ∀fuel x,x∈s.graph.NODES → InputsAway s u v x → ∀r∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel x,
      ∃out∈DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
        (stdFuel (deduction s u v p).graph) (location u v x),DeductionVariant u v p x r out := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have boundary := DLDS.Flow.Fusion.matched_boundary s.graph u v p matched
  have seeds := trace_addresses trace (initial_addresses k)
  have lift (x : Vertex) (hx : x∈s.graph.NODES) (r : _root_.DLDS.Flow.Routes.Route)
      (raw : r∈DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
        (stdFuel (deduction s u v p).graph+1) (location u v x)) :
      r∈DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
        (stdFuel (deduction s u v p).graph) (location u v x) :=
    child.route_at_standard _ (DLDS.Compression.ContractionAlgebra.endpoint_member s.graph u v x p pair.1 pair.2.2.1 hx) _ r raw
  intro fuel
  induction fuel with
  | zero => intro x hx safe r prior; contradiction
  | succ fuel ih =>
    intro x hx safe r prior
    by_cases chosen : FreshSide u v x
    · refine ⟨(r.1,deductionChannel u v p x::r.2.tail),
        mue_deduction_fresh_route trace head p matched x chosen child (fuel+1) r prior,?_⟩
      simp [DeductionVariant,chosen]
    have away : ¬FreshSide u v x := chosen
    have wordSets := mue_deduction_words_away trace head p matched x hx away safe
    cases (DLDS.Flow.local_iff _ _ _ _ _).mp prior with
    | hyp selected hs =>
      rename_i ss seed
      have bound := List.all_eq_true.mp (DLDS.Compression.SharingFamily.Preservation.and_true.mp selected.2).2 seed hs
      have updatedMember : (match seed with | .plain => .plain | .addressed start word => .addressed (location u v start) word)
          ∈.plain::addresses (deductionGraph s.graph u v p) (location u v x) := by
        cases seed with
        | plain => simp
        | addressed start word =>
          have record : path start x word∈s.graph.PATHS := by simpa [authorizedB,seedBoundB] using bound
          have moved := mue_deduction_retained_record trace head p matched _ record away
          apply List.mem_cons_of_mem
          exact List.mem_map.mpr ⟨_,List.mem_filter.mpr ⟨moved,by simp [DLDS.Compression.Contraction.mapAncestor,location]⟩,rfl⟩
      refine ⟨(_root_.DLDS.Flow.normalizeDep [x.FORMULA],seed.word),lift x hx _ ?_,by simp [DeductionVariant,chosen]⟩
      apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
      have result := DLDS.Flow.Local.hyp
        (prior:=DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph (stdFuel (deduction s u v p).graph))
        (deduction_selected s u v x p matched _ selected) updatedMember
      cases seed <;> simpa only [Seed.word,location_formula u v boundary.sameFormula] using result
    | intro selected input crossed word =>
      rename_i a inputUse ss r tail w
      have listed := selected_input_listed s frame.incidence x _ selected inputUse (by simp [Rule.inputs])
      have inputSafe := mue_inputs_away trace head x away _ selected inputUse (by simp [Rule.inputs])
      obtain ⟨updated,hn,variant⟩ := ih inputUse.port listed inputSafe r input
      have edge := selected_edge selected inputUse (by simp [Rule.inputs])
      have updatedCross := mue_deduction_variant_cross trace head p matched x inputUse edge r updated tail variant crossed
      have seedEq : ss=addresses s.graph x := seeds _ selected.1
      have admitted : w∈DLDS.Flow.SeedFirstProduction.words updated.2.isEmpty ((transportUse u v p inputUse).colour==0)
          tail (addresses (deductionGraph s.graph u v p) (location u v x)) := by
        apply (words_membership_congr _ _ wordSets _ _ tail w).mp
        by_cases atSelected : FreshSide u v inputUse.port
        · have emitted := mue_separate_word_from_fresh trace head p matched separate x inputUse edge atSelected
            fuel r input tail crossed r.2.isEmpty (inputUse.colour==0) w (seedEq ▸ word)
          rw [emitted,deduction_variant_nonempty variant atSelected]
          exact ordinary_nonempty_input _ _ _
        · have eq := deduction_variant_away variant atSelected
          have colour := mue_deduction_unchanged_colour trace head p matched _ edge atSelected
          change (transportUse u v p inputUse).colour=inputUse.colour at colour
          simpa only [eq,colour] using (seedEq ▸ word)
      refine ⟨(depRemove r.1 a,w),lift x hx _ ?_,by simp [DeductionVariant,chosen]⟩
      apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
      have result := DLDS.Flow.Local.intro (deduction_selected s u v x p matched _ selected)
        (by simpa only [transportProduction,transportUse] using hn) updatedCross
        (by simpa only [transportProduction] using admitted)
      simpa only [variant.1] using result
    | elim selected major minor cm cn word =>
      rename_i m n ss rm rn tail w
      have lm := selected_input_listed s frame.incidence x _ selected m (by simp [Rule.inputs])
      have ln := selected_input_listed s frame.incidence x _ selected n (by simp [Rule.inputs])
      have sm := mue_inputs_away trace head x away _ selected m (by simp [Rule.inputs])
      have sn := mue_inputs_away trace head x away _ selected n (by simp [Rule.inputs])
      obtain ⟨updatedM,hm,vm⟩ := ih m.port lm sm rm major
      obtain ⟨updatedN,hn,vn⟩ := ih n.port ln sn rn minor
      have em := selected_edge selected m (by simp [Rule.inputs])
      have en := selected_edge selected n (by simp [Rule.inputs])
      have crossM := mue_deduction_variant_cross trace head p matched x m em rm updatedM tail vm cm
      have crossN := mue_deduction_variant_cross trace head p matched x n en rn updatedN tail vn cn
      have seedEq : ss=addresses s.graph x := seeds _ selected.1
      have admitted : w∈DLDS.Flow.SeedFirstProduction.words (updatedM.2.isEmpty && updatedN.2.isEmpty)
          ((transportUse u v p m).colour==0 && (transportUse u v p n).colour==0)
          tail (addresses (deductionGraph s.graph u v p) (location u v x)) := by
        apply (words_membership_congr _ _ wordSets _ _ tail w).mp
        by_cases changed : FreshSide u v m.port ∨ FreshSide u v n.port
        · have emitted : w=tail := by
            rcases changed with left|right
            · exact mue_separate_word_from_fresh trace head p matched separate x m em left fuel rm major tail cm
                (rm.2.isEmpty && rn.2.isEmpty) (m.colour==0 && n.colour==0) w (seedEq ▸ word)
            · exact mue_separate_word_from_fresh trace head p matched separate x n en right fuel rn minor tail cn
                (rm.2.isEmpty && rn.2.isEmpty) (m.colour==0 && n.colour==0) w (seedEq ▸ word)
          have nonempty : (updatedM.2.isEmpty && updatedN.2.isEmpty)=false := by
            rcases changed with left|right
            · simp [deduction_variant_nonempty vm left]
            · simp [deduction_variant_nonempty vn right]
          rw [emitted,nonempty]
          exact ordinary_nonempty_input _ _ _
        · have am : ¬FreshSide u v m.port := fun h=>changed (Or.inl h)
          have an : ¬FreshSide u v n.port := fun h=>changed (Or.inr h)
          have eqM := deduction_variant_away vm am
          have eqN := deduction_variant_away vn an
          have mc := mue_deduction_unchanged_colour trace head p matched _ em am
          have nc := mue_deduction_unchanged_colour trace head p matched _ en an
          change (transportUse u v p m).colour=m.colour at mc
          change (transportUse u v p n).colour=n.colour at nc
          simpa only [eqM,eqN,mc,nc] using (seedEq ▸ word)
      refine ⟨(mergeDependencies rn.1 rm.1,w),lift x hx _ ?_,by simp [DeductionVariant,chosen]⟩
      apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
      have result := DLDS.Flow.Local.elim (deduction_selected s u v x p matched _ selected)
        (by simpa only [transportProduction,transportUse] using hm) (by simpa only [transportProduction,transportUse] using hn)
        crossM crossN (by simpa only [transportProduction] using admitted)
      simpa only [vm.1,vn.1] using result

end DLDS.Compression.Ancestry.AncestrySchedule
