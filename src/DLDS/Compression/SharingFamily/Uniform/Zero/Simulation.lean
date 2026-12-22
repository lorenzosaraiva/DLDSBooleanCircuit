import DLDS.Compression.SharingFamily.Uniform.MDE.Routes
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.Labels
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.Seeds
import DLDS.Compression.SharingFamily.Uniform.Zero.Delivery
import DLDS.Compression.SharingFamily.Uniform.Zero.Fan

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Flow.AuthorizedDependencyCoherence DLDS.Compression.SharingDependencyCoherence
namespace DLDS.Compression.Ancestry.Uniform

theorem fan_label_weak (k : Nat) (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (labels : Labels k s.graph) (matched : DLDS.Compression.Fan.plan s u v=.ok p)
    (nonempty : p.freshUse.DEPENDENCY≠[]) : p.label=[] ∨ p.label=p.freshUse.DEPENDENCY := by
  have pair := DLDS.Compression.Fan.plan_pair s u v p matched
  have presentation := DLDS.Compression.Fan.plan_presentation s u v p matched
  have freshEdge : p.freshUse∈s.graph.EDGES ∧ p.freshUse.START=v := by
    apply (DLDS.Compression.Fan.outgoing_member _ _ _).mp
    rw [presentation.fresh]; simp
  have freshLabel : p.freshUse.DEPENDENCY=Γ k v := by
    rcases labels p.freshUse freshEdge.1 with empty|same
    · contradiction
    · simpa only [freshEdge.2] using same
  rw [freshLabel,presentation.label]
  cases hc : p.common with
  | nil => exact Or.inr freshLabel
  | cons common rest =>
    have prior : common∈p.priorUses := (List.mem_filter.mp (presentation.groups ▸ (show common∈p.common by rw [hc]; simp))).1
    rw [presentation.prior] at prior
    have edge := (DLDS.Compression.Fan.outgoing_member _ _ _).mp prior
    have gamma := identification_compatible k u v pair.1 pair.2
    simpa only [edge.2,gamma] using labels common edge.1

theorem zero_fan_use (u v x : Vertex) (p : DLDS.Compression.Fan.Plan) (zero : p.channel=0)
    (freshZero : p.freshUse.COLOUR=0) (label : p.label=[] ∨ p.label=p.freshUse.DEPENDENCY)
    (input : Use Vertex) :
    (DLDS.Compression.Fan.useMap u v p x input).colour=input.colour ∧
    ((DLDS.Compression.Fan.useMap u v p x input).label=[] ∨ (DLDS.Compression.Fan.useMap u v p x input).label=input.label) := by
  by_cases same : input.edge id x=p.freshUse
  · have colour : input.colour=0 := (congrArg Deduction.COLOUR same).trans freshZero
    have dep : input.label=p.freshUse.DEPENDENCY := congrArg Deduction.DEPENDENCY same
    simpa [DLDS.Compression.Fan.useMap,same,zero,colour,dep] using label
  · simp [DLDS.Compression.Fan.useMap,same,Use.map]

theorem zero_fan_routes {k} (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (seeds : DerivedAddresses s)
    (zero : p.channel=0) (freshZero : p.freshUse.COLOUR=0)
    (label : p.label=[] ∨ p.label=p.freshUse.DEPENDENCY)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) :
    ∀fuel x,x∈s.graph.NODES → ∀r∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel x,
      ∃out∈DLDS.Flow.SeedFirstProduction.evaluate (DLDS.Compression.Fan.applyPlan s u v p).productionList (DLDS.Compression.Fan.applyPlan s u v p).graph fuel (location u v x),
        ZeroVariant (x=u ∨ x=v) r out := by
  have pair := DLDS.Compression.Fan.plan_pair s u v p matched
  have different := (DLDS.Compression.Fan.plan_checks s u v p matched).1
  have presentation := DLDS.Compression.Fan.plan_presentation s u v p matched
  have uses := fun x => zero_fan_use u v x p zero freshZero label
  have delivery (x : Vertex) (hx : x∈s.graph.NODES) (e next z : Bool) (weak : next=true → e=true)
      (tail w : ColourPath) (prior : w∈DLDS.Flow.SeedFirstProduction.words e z tail (addresses s.graph x)) :
      ∃out∈DLDS.Flow.SeedFirstProduction.words next z tail (addresses (DLDS.Compression.Fan.graph s.graph u v p) (location u v x)),
        out=w ∨ (x=u ∨ x=v) ∧ w=[] ∧ out=[0] := by
    apply zero_words_delivery (x=u ∨ x=v) _ _ (zero_fan_seed_extension s u v x p zero matched) _
      (zero_fan_seed s u v x p zero) e next z weak tail w prior
    intro away word member
    exact (zero_fan_words_away s u v x p frame hu hx different pair.2
      (fun eq=>away (Or.inl eq)) (fun eq=>away (Or.inr eq)) zero matched word).mpr member
  intro fuel
  induction fuel with
  | zero => intro x hx r member; contradiction
  | succ fuel ih =>
    intro x hx r member
    cases (DLDS.Flow.local_iff _ _ _ _ _).mp member with
    | hyp selected hs =>
      rename_i ss seed
      have updatedSelected := DLDS.Compression.Fan.mapped_selected s u v x p presentation pair.2 _ selected
      have bound := List.all_eq_true.mp (DLDS.Compression.SharingFamily.Preservation.and_true.mp selected.2).2 seed hs
      have updatedMember : (match seed with | .plain => .plain | .addressed start word => .addressed (location u v start) word)
          ∈.plain::addresses (DLDS.Compression.Fan.graph s.graph u v p) (location u v x) := by
        cases seed with
        | plain => simp
        | addressed start word =>
          have record : path start x word∈s.graph.PATHS := by simpa [authorizedB,seedBoundB] using bound
          have moved := zero_fan_record_kept s u v p zero matched _ record
          apply List.mem_cons_of_mem
          exact List.mem_map.mpr ⟨_,List.mem_filter.mpr ⟨moved,by simp [DLDS.Compression.Contraction.mapAncestor,location]⟩,rfl⟩
      refine ⟨(_root_.DLDS.Flow.normalizeDep [x.FORMULA],seed.word),?_,zero_variant_refl _ _⟩
      apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
      have result := DLDS.Flow.Local.hyp (prior:=DLDS.Flow.SeedFirstProduction.evaluate (DLDS.Compression.Fan.applyPlan s u v p).productionList
        (DLDS.Compression.Fan.applyPlan s u v p).graph fuel) updatedSelected updatedMember
      cases seed <;> simpa only [Seed.word,DLDS.Compression.Fan.production,location_formula u v pair.2] using result
    | intro selected input crossed word =>
      rename_i a inputUse ss r tail w
      have listed := selected_input_listed s frame.incidence x _ selected inputUse (by simp [Rule.inputs])
      obtain ⟨updated,hn,variant⟩ := ih inputUse.port listed r input
      have updatedCross := zero_variant_cross inputUse (DLDS.Compression.Fan.useMap u v p x inputUse) (uses x inputUse).1 (uses x inputUse).2 r updated tail variant crossed
      have seedEq : ss=addresses s.graph x := seeds _ selected.1
      obtain ⟨out,admitted,change⟩ := delivery x hx r.2.isEmpty updated.2.isEmpty (inputUse.colour==0)
        (zero_variant_empty variant) tail w (seedEq ▸ word)
      refine ⟨(depRemove r.1 a,out),?_,⟨rfl,change⟩⟩
      apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
      have result := DLDS.Flow.Local.intro
        (DLDS.Compression.Fan.mapped_selected s u v x p presentation pair.2 _ selected)
        (by simpa only [DLDS.Compression.Fan.production,DLDS.Compression.Fan.useMap_port] using hn) updatedCross
        (by simpa only [DLDS.Compression.Fan.production,(uses x inputUse).1] using admitted)
      simpa only [variant.1] using result
    | elim selected major minor cm cn word =>
      rename_i m n ss rm rn tail w
      have lm := selected_input_listed s frame.incidence x _ selected m (by simp [Rule.inputs])
      have ln := selected_input_listed s frame.incidence x _ selected n (by simp [Rule.inputs])
      obtain ⟨updatedM,hm,vm⟩ := ih m.port lm rm major
      obtain ⟨updatedN,hn,vn⟩ := ih n.port ln rn minor
      have updatedMcross := zero_variant_cross m (DLDS.Compression.Fan.useMap u v p x m) (uses x m).1 (uses x m).2 rm updatedM tail vm cm
      have updatedNcross := zero_variant_cross n (DLDS.Compression.Fan.useMap u v p x n) (uses x n).1 (uses x n).2 rn updatedN tail vn cn
      have seedEq : ss=addresses s.graph x := seeds _ selected.1
      have weak : (updatedM.2.isEmpty && updatedN.2.isEmpty)=true → (rm.2.isEmpty && rn.2.isEmpty)=true := by
        intro empty
        exact DLDS.Compression.SharingFamily.Preservation.and_true.mpr ⟨zero_variant_empty vm (DLDS.Compression.SharingFamily.Preservation.and_true.mp empty).1,
          zero_variant_empty vn (DLDS.Compression.SharingFamily.Preservation.and_true.mp empty).2⟩
      obtain ⟨out,admitted,change⟩ := delivery x hx (rm.2.isEmpty && rn.2.isEmpty) (updatedM.2.isEmpty && updatedN.2.isEmpty)
        (m.colour==0 && n.colour==0) weak tail w (seedEq ▸ word)
      refine ⟨(mergeDependencies rn.1 rm.1,out),?_,⟨rfl,change⟩⟩
      apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
      have result := DLDS.Flow.Local.elim
        (DLDS.Compression.Fan.mapped_selected s u v x p presentation pair.2 _ selected)
        (by simpa only [DLDS.Compression.Fan.production,DLDS.Compression.Fan.useMap_port] using hm)
        (by simpa only [DLDS.Compression.Fan.production,DLDS.Compression.Fan.useMap_port] using hn) updatedMcross updatedNcross
        (by simpa only [DLDS.Compression.Fan.production,(uses x m).1,(uses x n).1] using admitted)
      simpa only [vm.1,vn.1] using result

end DLDS.Compression.Ancestry.Uniform
