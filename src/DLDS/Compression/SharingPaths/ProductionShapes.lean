import DLDS.Compression.SharingPaths.FormulaIncidence
 

namespace DLDS.Size.SharingFamily
open DLDS.Flow DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
open DLDS.Compression DLDS.Compression.SharingFamily DLDS.Compression.SharingDependencyCoherence
open DLDS.Compression.Ancestry.Uniform DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.HorizontalCompressionInput
open DLDS.Flow.AuthorizedDependencyCoherence

private theorem initial_selected {k x p} (hp : (x,p)∈(DLDS.Compression.SharingFamily.initial k).productionList) :
    x∈(DLDS.Compression.SharingFamily.initial k).graph.NODES ∧ ProductionRows.Selected (DLDS.Compression.SharingFamily.initial k).productionList (DLDS.Compression.SharingFamily.initial k).graph x p := by
  have h := (initial_frame k).incidence.authorized
  unfold SharingActions.authorized at h
  have parts := Bool.and_eq_true_iff.mp (List.all_eq_true.mp h (x,p) hp)
  exact ⟨List.contains_iff_mem.mp parts.1,hp,parts.2⟩

private theorem initial_single {k x p q} (hp : (x,p)∈(DLDS.Compression.SharingFamily.initial k).productionList) (hq : (x,q)∈(DLDS.Compression.SharingFamily.initial k).productionList) : p=q := by
  obtain ⟨a,_,ea⟩ := List.mem_map.mp hp
  obtain ⟨b,_,eb⟩ := List.mem_map.mp hq
  have eq : placement (tree k) 0 1 a=placement (tree k) 0 1 b := (congrArg Prod.fst ea).trans (congrArg Prod.fst eb).symm
  obtain rfl := tree_placement_injective _ _ _ eq
  exact (congrArg Prod.snd ea).symm.trans (congrArg Prod.snd eb)

private def premiseFormulas (p : Production) := p.inputs.map (fun u=>u.port.FORMULA)

private theorem original_premises {k x y p q} (hp : (x,p)∈(DLDS.Compression.SharingFamily.initial k).productionList) (hq : (y,q)∈(DLDS.Compression.SharingFamily.initial k).productionList)
    (eq : _root_.DLDS.Flow.Size.shapeKey x=_root_.DLDS.Flow.Size.shapeKey y) : premiseFormulas p=premiseFormulas q := by
  have lv : x.LEVEL=y.LEVEL := congrArg Prod.fst eq
  have fm : x.FORMULA=y.FORMULA := congrArg Prod.snd eq
  by_cases a : introRule p=true
  · obtain rfl := initial_intro_levels k (x,p) hp a y (initial_selected hq).1 lv.symm
    rw [initial_single hp hq]
  by_cases b : introRule q=true
  · obtain rfl := initial_intro_levels k (y,q) hq b x (initial_selected hp).1 lv
    rw [initial_single hp hq]
  obtain ⟨s,hs,ps⟩ := initial_body_types k x p hp (Bool.eq_false_iff.mpr a)
  obtain ⟨s',hs',ps'⟩ := initial_body_types k y q hq (Bool.eq_false_iff.mpr b)
  obtain rfl := body_schema_injective (hs.symm.trans (fm.trans hs'))
  exact ps.trans ps'.symm

private theorem marked_rule (t : DLDS.NaturalDeduction.Tree) (l n : Nat) (p : Ports t)
    (h : (placement t l n p).HYPOTHESIS=true) : ∃ seeds,(treeSpec t).rule p=.hyp seeds := by
  induction t generalizing l n with
  | hyp => exact ⟨_,rfl⟩
  | intro a b t ih =>
    cases p with
    | none => contradiction
    | some i =>
      obtain ⟨s,eq⟩ := ih _ _ i h
      simp [treeSpec,eq,Rule.map]
  | elim a b t u ih jh =>
    cases p with
    | none => contradiction
    | some i =>
      cases i with
      | inl i =>
        obtain ⟨s,eq⟩ := ih _ _ i h
        simp [treeSpec,eq,Rule.map]
      | inr i =>
        obtain ⟨s,eq⟩ := jh _ _ i h
        simp [treeSpec,eq,Rule.map]

private theorem key_assignment {k x y} (same : _root_.DLDS.Flow.Size.shapeKey x=_root_.DLDS.Flow.Size.shapeKey y) : Γ k x=Γ k y :=
  identification_compatible k x y (congrArg Prod.fst same) (congrArg Prod.snd same)

private theorem marked_assignment {k d v} (inc : FormulaIncidence (DLDS.Compression.SharingFamily.initial k).graph d) (hv : v∈d.NODES) (mark : v.HYPOTHESIS=true) :
    normalizeDep [v.FORMULA]=Γ k v := by
  obtain ⟨x,hx,flag,eq⟩ := inc.1 v hv mark
  have listed : x∈(ports (tree k)).map (placement (tree k) 0 1) := by rw [placement_nodes];exact hx
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp listed
  obtain ⟨seeds,shape⟩ := marked_rule _ _ _ p flag
  have member : (placement (tree k) 0 1 p,((treeSpec (tree k)).rule p).map (placement _ 0 1))∈(DLDS.Compression.SharingFamily.initial k).productionList :=
    List.mem_map.mpr ⟨p,hp,rfl⟩
  have computes := (initial_frame k).coherent _ member
  rw [shape] at computes
  rw [← key_assignment eq,← show (placement (tree k) 0 1 p).FORMULA=v.FORMULA from congrArg Prod.snd eq]
  exact computes

/-- Each selected use has an original production at the same conclusion position and an input with the same premise position. -/
private theorem original_input {k d v p} (inc : FormulaIncidence (DLDS.Compression.SharingFamily.initial k).graph d) (sel : ProductionRows.Selected (productions d) d v p)
    (u : Use Vertex) (member : u∈p.inputs) :
    ∃ x q,(x,q)∈(DLDS.Compression.SharingFamily.initial k).productionList ∧ _root_.DLDS.Flow.Size.shapeKey x=_root_.DLDS.Flow.Size.shapeKey v ∧
      ∃ i∈q.inputs,_root_.DLDS.Flow.Size.shapeKey i.port=_root_.DLDS.Flow.Size.shapeKey u.port := by
  have h := sel.2
  simp only [authorizedB,Bool.and_eq_true] at h
  have edge := DLDS.Flow.Semantic.mem_incoming_mem_edges v _ (of_decide_eq_true (List.all_eq_true.mp h.1.2 u member))
  obtain ⟨e,he,left,right⟩ := inc.2 _ edge
  obtain ⟨x,q,hq,i,hi,rfl⟩ := (initial_frame k).incidence.presented e he
  exact ⟨x,q,hq,right,i,hi,left⟩

private theorem body_no_introduction {k x m n seeds a f} (entry : (x,.elim m n seeds)∈(DLDS.Compression.SharingFamily.initial k).productionList)
    (arrow : x.FORMULA=a >> f) : f∉premiseFormulas (.elim m n seeds) := by
  obtain ⟨s,eq,inputs⟩ := initial_body_types k x _ entry rfl
  have form := eq.symm.trans arrow
  change f∉List.map (fun i : Use Vertex=>i.port.FORMULA) _ 
  rw [inputs]
  cases s with
  | base => simp [BodySchema.inputs]
  | function i => simp [BodySchema.inputs]
  | outer i => cases form
  | inner i =>
    have ef : atom (i+1)=f := (Formula.implication.inj form).2
    subst f
    simp only [BodySchema.inputs,List.map_cons,List.map_nil,List.mem_cons,List.not_mem_nil,or_false,not_or]
    constructor
    · intro h;cases h
    · intro h;have z := atom_injective h;omega
private theorem membership_vertex {g v p} (member : (v,p)∈productions g) : v∈g.NODES := by
  obtain ⟨x,hx,row⟩ := List.mem_flatMap.mp (List.mem_eraseDups.mp (List.mem_filter.mp member).1)
  obtain ⟨q,_,same⟩ := List.mem_map.mp row
  have h : x=v := congrArg Prod.fst same
  simpa only [←h] using hx

private theorem matching_arrows {a b c d f : Formula} (aType : a=b >> f) (cType : c=d >> f)
    (cm : c=a ∨ c=b) (dm : d=a ∨ d=b) : c=a ∧ d=b := by
  rcases cm with rfl | rfl
  · exact ⟨rfl,(Formula.implication.inj (cType.symm.trans aType)).1⟩
  · rcases dm with rfl | rfl
    all_goals have x := congrArg sizeOf cType
    all_goals have y := congrArg sizeOf aType
    all_goals simp at x y
    all_goals omega

private theorem selected_formula {tb g v p} (s : ProductionRows.Selected tb g v p) : typedB v p=true :=
  (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp s.2).1).1

/-- Every full-table production computes the same dependency assignment as the original sharing proof. -/
theorem full_coherent_of_incidence (k : Nat) (d : Graph) (inc : FormulaIncidence (DLDS.Compression.SharingFamily.initial k).graph d) (levels : UnitLevels d) : ProductionsCoherent (productions d) (Γ k) := by
  rintro ⟨v,p⟩ member
  have selected : ProductionRows.Selected _ _ v p := ⟨member,productions_authorized _ _ _ member⟩
  have typed := selected_formula selected
  have origin := @original_input k d v p inc selected
  have inputLevel := selected_use_level levels selected
  cases p with
  | hyp seeds => exact marked_assignment inc (membership_vertex member) typed
  | intro a u seeds =>
    obtain ⟨x,p,entry,key,i,hi,source⟩ := origin u (by simp [Rule.inputs])
    have sourceForm : i.port.FORMULA=u.port.FORMULA := congrArg Prod.snd source
    have form : x.FORMULA=a >> u.port.FORMULA := (congrArg Prod.snd key).trans (beq_iff_eq.mp typed)
    have old := (initial_frame k).coherent (x,p) entry
    have typeOld := selected_formula (initial_selected entry).2
    cases p with
    | hyp => contradiction
    | intro b j s =>
      obtain rfl := List.mem_singleton.mp hi
      have eq : b=a := (Formula.implication.inj ((beq_iff_eq.mp typeOld).symm.trans form)).1
      subst b
      change depRemove (Γ k u.port) a=Γ k v
      rw [←key_assignment source,←key_assignment key];exact old
    | elim m n s =>
      have bad := body_no_introduction entry form
      exact False.elim (bad (List.mem_map.mpr ⟨i,hi,sourceForm⟩))
  | elim m n seeds =>
    have hm : m∈(Rule.elim m n seeds).inputs := List.mem_cons_self ..
    have hn : n∈(Rule.elim m n seeds).inputs := List.mem_cons_of_mem _ (List.mem_cons_self ..)
    obtain ⟨x,p,entry,key,i,hi,source⟩ := origin m hm
    obtain ⟨y,q,entry',key',j,hj,source'⟩ := origin n hn
    have fm : m.port.FORMULA∈premiseFormulas p := List.mem_map.mpr ⟨i,hi,congrArg Prod.snd source⟩
    have fn : n.port.FORMULA∈premiseFormulas p := by
      rw [original_premises entry entry' (key.trans key'.symm)]
      exact List.mem_map.mpr ⟨j,hj,congrArg Prod.snd source'⟩
    have oldSel := (initial_selected entry).2
    have old := (initial_frame k).coherent (x,p) entry
    have typed' := selected_formula oldSel
    have tf : m.port.FORMULA=n.port.FORMULA >> v.FORMULA := beq_iff_eq.mp typed
    cases p with
    | hyp => contradiction
    | intro b i ss =>
      have mf := List.mem_singleton.mp fm
      have nf := List.mem_singleton.mp fn
      have impossible := congrArg sizeOf ((mf.trans nf.symm).symm.trans tf)
      simp at impossible
      omega
    | elim u z ss =>
      have oldType : u.port.FORMULA=z.port.FORMULA >> v.FORMULA := by
        rw [←show x.FORMULA=v.FORMULA from congrArg Prod.snd key];exact beq_iff_eq.mp typed'
      simp only [premiseFormulas,Rule.inputs,List.map_cons,List.map_nil,List.mem_cons,List.not_mem_nil,or_false] at fm fn
      have forms := matching_arrows oldType tf fm fn
      have ctx (a b : Use Vertex) (ha : a∈(Rule.elim m n seeds).inputs) (hb : b∈(Rule.elim u z ss).inputs)
          (same : a.port.FORMULA=b.port.FORMULA) : Γ k a.port=Γ k b.port := by
        apply identification_compatible _ _ _ _ same
        rw [inputLevel a ha,selected_use_level (initial_frame k).levels oldSel b hb,show x.LEVEL=v.LEVEL from congrArg Prod.fst key]
      change mergeDependencies (Γ k n.port) (Γ k m.port)=Γ k v
      rw [ctx n z hn (by simp [Rule.inputs]) forms.2,ctx m u hm (by simp [Rule.inputs]) forms.1,←key_assignment key]
      exact old

theorem completed_full_coherent (k : Nat) : ProductionsCoherent (productions (Output.execute k).state.graph) (Γ k) :=
  full_coherent_of_incidence k _ (completed_formula_incidence k) (Output.execute_frame k).levels

theorem completed_valid (k : Nat) : Valid (Output.execute k).state.graph := by
  apply (valid_iff_root_dependencies k).mpr
  intro r hr
  exact (evaluate_dependencies (enabled_of_productionList (completed_full_coherent k)) _ _ _ hr).trans
    (Fan.zero_assignment k _ (DLDS.Compression.SharingFamily.Prefix.root_level k))

end DLDS.Size.SharingFamily
