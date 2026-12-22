import DLDS.Compression.SharingFamily.MUEPhase.Rule.Common

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_deduction_common_routes {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (rest : List (Vertex×Vertex)) (head : pending .mue s.graph=(u,v)::rest)
    (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (common : p.edgeCase=true)
    (child : Frame k (deduction s u v p)) :
    ∀fuel x,x∈s.graph.NODES → InputsAway s u v x →
      ∀r∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel x,
      ∃out∈DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
        (stdFuel (deduction s u v p).graph) (location u v x),ZeroVariant (FreshSide u v x) r out := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have boundary := DLDS.Flow.Fusion.matched_boundary s.graph u v p matched
  have colours := mue_common_all_colours trace head p matched common
  have seeds := trace_addresses trace (initial_addresses k)
  have lift (x : Vertex) (hx : x∈s.graph.NODES) (r : _root_.DLDS.Flow.Routes.Route)
      (raw : r∈DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
        (stdFuel (deduction s u v p).graph+1) (location u v x)) :
      r∈DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
        (stdFuel (deduction s u v p).graph) (location u v x) :=
    child.route_at_standard _ (DLDS.Compression.ContractionAlgebra.endpoint_member s.graph u v x p pair.1 pair.2.2.1 hx) _ r raw
  intro fuel
  induction fuel with
  | zero => intro x hx outside r prior; contradiction
  | succ fuel ih =>
    intro x hx outside r prior
    by_cases atFresh : FreshSide u v x
    · exact mue_common_fresh_variant trace head p matched common x atFresh child (fuel+1) r prior
    have wordSets := mue_deduction_words_away trace head p matched x hx atFresh outside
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
          have moved := mue_deduction_retained_record trace head p matched _ record atFresh
          apply List.mem_cons_of_mem
          exact List.mem_map.mpr ⟨_,List.mem_filter.mpr ⟨moved,by simp [DLDS.Compression.Contraction.mapAncestor,location]⟩,rfl⟩
      refine ⟨(_root_.DLDS.Flow.normalizeDep [x.FORMULA],seed.word),lift x hx _ ?_,zero_variant_refl _ _⟩
      apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
      have result := DLDS.Flow.Local.hyp
        (prior:=DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph (stdFuel (deduction s u v p).graph))
        (deduction_selected s u v x p matched _ selected) updatedMember
      cases seed <;> simpa only [Seed.word,location_formula u v boundary.sameFormula] using result
    | intro selected input crossed word =>
      rename_i a inputUse ss r tail w
      have listed := selected_input_listed s frame.incidence x _ selected inputUse (by simp [Rule.inputs])
      have safe := mue_inputs_away trace head x atFresh _ selected inputUse (by simp [Rule.inputs])
      obtain ⟨updated,hn,variant⟩ := ih inputUse.port listed safe r input
      have edge := selected_edge selected inputUse (by simp [Rule.inputs])
      have colour := colours _ edge
      change (transportUse u v p inputUse).colour=inputUse.colour at colour
      have updatedCross := transport_variant_cross s.graph u v x p colours inputUse edge r updated tail variant crossed
      have seedEq : ss=addresses s.graph x := seeds _ selected.1
      have weakened := words_empty_weaken r.2.isEmpty updated.2.isEmpty (inputUse.colour==0) tail _
        (zero_variant_empty variant) (seedEq ▸ word)
      have admitted := (words_membership_congr _ _ wordSets updated.2.isEmpty (inputUse.colour==0) tail w).mp weakened
      refine ⟨(depRemove r.1 a,w),lift x hx _ ?_,zero_variant_refl _ _⟩
      apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
      have result := DLDS.Flow.Local.intro (deduction_selected s u v x p matched _ selected)
        (by simpa only [transportProduction,transportUse] using hn) updatedCross
        (by simpa only [transportProduction,colour] using admitted)
      simpa only [variant.1] using result
    | elim selected major minor cm cn word =>
      rename_i m n ss rm rn tail w
      have lm := selected_input_listed s frame.incidence x _ selected m (by simp [Rule.inputs])
      have ln := selected_input_listed s frame.incidence x _ selected n (by simp [Rule.inputs])
      have sm := mue_inputs_away trace head x atFresh _ selected m (by simp [Rule.inputs])
      have sn := mue_inputs_away trace head x atFresh _ selected n (by simp [Rule.inputs])
      obtain ⟨updatedM,hm,vm⟩ := ih m.port lm sm rm major
      obtain ⟨updatedN,hn,vn⟩ := ih n.port ln sn rn minor
      have em := selected_edge selected m (by simp [Rule.inputs])
      have en := selected_edge selected n (by simp [Rule.inputs])
      have mc := colours _ em
      have nc := colours _ en
      change (transportUse u v p m).colour=m.colour at mc
      change (transportUse u v p n).colour=n.colour at nc
      have crossM := transport_variant_cross s.graph u v x p colours m em rm updatedM tail vm cm
      have crossN := transport_variant_cross s.graph u v x p colours n en rn updatedN tail vn cn
      have seedEq : ss=addresses s.graph x := seeds _ selected.1
      have weak : (updatedM.2.isEmpty && updatedN.2.isEmpty)=true → (rm.2.isEmpty && rn.2.isEmpty)=true := by
        intro h
        exact DLDS.Compression.SharingFamily.Preservation.and_true.mpr ⟨zero_variant_empty vm (DLDS.Compression.SharingFamily.Preservation.and_true.mp h).1,
          zero_variant_empty vn (DLDS.Compression.SharingFamily.Preservation.and_true.mp h).2⟩
      have weakened := words_empty_weaken (rm.2.isEmpty && rn.2.isEmpty) (updatedM.2.isEmpty && updatedN.2.isEmpty)
        (m.colour==0 && n.colour==0) tail _ weak (seedEq ▸ word)
      have admitted := (words_membership_congr _ _ wordSets (updatedM.2.isEmpty && updatedN.2.isEmpty)
        (m.colour==0 && n.colour==0) tail w).mp weakened
      refine ⟨(mergeDependencies rn.1 rm.1,w),lift x hx _ ?_,zero_variant_refl _ _⟩
      apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
      have result := DLDS.Flow.Local.elim (deduction_selected s u v x p matched _ selected)
        (by simpa only [transportProduction,transportUse] using hm) (by simpa only [transportProduction,transportUse] using hn)
        crossM crossN (by simpa only [transportProduction,mc,nc] using admitted)
      simpa only [vm.1,vn.1] using result

theorem mue_deduction_common_reading {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (rest : List (Vertex×Vertex)) (head : pending .mue s.graph=(u,v)::rest)
    (p : DLDS.Compression.Contraction.Plan) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (common : p.edgeCase=true) :
    ∀fuel,DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel (DLDS.Compression.SharingFamily.Prefix.originalRoot k) ⊆
      DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
        (stdFuel (deduction s u v p).graph) (DLDS.Compression.SharingFamily.Prefix.originalRoot k) := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have supported := mue_matched_supported trace u v member p matched
  have nextEq : next .mue s u v=some (p.ruleName++"+ancestry-paths",deduction s u v p) := by simp [next,matched,supported]
  obtain ⟨a,actionEq,stateEq⟩ := action_exists_of_next .mue s u v pair.2.1 _ _ nextEq
  have child : Frame k (deduction s u v p) := stateEq ▸ action_frame frame head a actionEq
  have positive := pending_positive frame member
  have rootU : DLDS.Compression.SharingFamily.Prefix.originalRoot k≠u := by
    intro eq; have lev := congrArg Vertex.LEVEL eq; rw [DLDS.Compression.SharingFamily.Prefix.root_level] at lev; omega
  have rootV : DLDS.Compression.SharingFamily.Prefix.originalRoot k≠v := by
    intro eq; have lev := congrArg Vertex.LEVEL eq; rw [DLDS.Compression.SharingFamily.Prefix.root_level] at lev; omega
  have away : ¬FreshSide u v (DLDS.Compression.SharingFamily.Prefix.originalRoot k) := by
    rintro ⟨h|h,_⟩
    · exact rootU h
    · exact rootV h
  have outside : InputsAway s u v (DLDS.Compression.SharingFamily.Prefix.originalRoot k) := by
    intro y hy e he eq
    have edge : e∈s.graph.EDGES ∧ e.END=y := by simpa [_root_.DLDS.Compression.MixedEliminationContraction.incoming] using he
    have level := frame.levels e edge.1
    rw [eq,DLDS.Compression.SharingFamily.Prefix.root_level] at level
    omega
  intro fuel r hr
  obtain ⟨out,ho,variant⟩ := mue_deduction_common_routes trace u v rest head p matched common child
    fuel (DLDS.Compression.SharingFamily.Prefix.originalRoot k) frame.root.1 outside r hr
  have words : out.2=r.2 := variant.2.elim id (fun h=>False.elim (away h.1))
  have same : out=r := Prod.ext variant.1 words
  rw [same,DLDS.Compression.SimpleFusion.endpoint_other u v (DLDS.Compression.SharingFamily.Prefix.originalRoot k) rootU rootV] at ho
  exact ho

theorem mue_deduction_common_gate {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (rest : List (Vertex×Vertex)) (head : pending .mue s.graph=(u,v)::rest)
    (p : DLDS.Compression.Contraction.Plan) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (common : p.edgeCase=true) (parent : sharedGate s=true) :
    ∃a,action .mue s u v=some a ∧ a.next=deduction s u v p ∧ sharedGate a.next=true := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have supported := mue_matched_supported trace u v member p matched
  have nextEq : next .mue s u v=some (p.ruleName++"+ancestry-paths",deduction s u v p) := by simp [next,matched,supported]
  obtain ⟨a,actionEq,stateEq⟩ := action_exists_of_next .mue s u v pair.2.1 _ _ nextEq
  have child : Frame k (deduction s u v p) := stateEq ▸ action_frame frame head a actionEq
  obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ (frame.gate_iff_live.mp parent)
  have moved := mue_deduction_common_reading trace u v rest head p matched common (stdFuel s.graph) hr
  refine ⟨a,actionEq,stateEq,?_⟩
  rw [stateEq]
  exact child.gate_iff_live.mpr (List.ne_nil_of_mem moved)

end DLDS.Compression.Ancestry.AncestrySchedule
