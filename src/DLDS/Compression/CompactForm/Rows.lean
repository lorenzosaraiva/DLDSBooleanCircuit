import DLDS.Compression.CompactForm.Geometry

 

namespace DLDS.Compression.ContractionScan
open DLDS.Flow DLDS.Flow.PastErasure DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
open DLDS.Flow.Routes DLDS.Flow.DerivedProductions DLDS.Size
open DLDS.Flow.Semantic

private theorem dedup_map {α β : Type} [DecidableEq α] [DecidableEq β]
    (f : α → β) (xs : List α) (inj : ∀ a∈xs, ∀ b∈xs,f a=f b → a=b) :
    (xs.map f).eraseDups=xs.eraseDups.map f := by
  cases eq : xs with
  | nil => rfl
  | cons x rest =>
    simp only [List.map_cons,List.eraseDups_cons]
    have filter : ((rest.map f).filter fun y => !(y == f x))=(rest.filter fun y => !(y==x)).map f := by
      apply filter_map_on
      intro y hy
      have h : (f y == f x) = (y == x) := Bool.eq_iff_iff.mpr (by
        simp only [beq_iff_eq]; exact ⟨inj y (by simp [eq,hy]) x (by simp [eq]),congrArg f⟩)
      rw [h]
    rw [filter,dedup_map f _ (by
      intro a ha b hb
      apply inj a (by rw [eq];exact List.mem_cons_of_mem _ (List.mem_filter.mp ha).1) b (by rw [eq];exact List.mem_cons_of_mem _ (List.mem_filter.mp hb).1))]
termination_by xs.length
decreasing_by simp_wf; have := List.length_filter_le (fun y : α => !(y==x)) rest; simp only [eq,List.length_cons]; omega

private theorem pool_map (g : Graph) (un : NumberUnique g) (sup : GraphSupported g) (v : Vertex) (hv : v∈g.NODES) :
    Export.pool (graph g) (vertex v)=(Export.pool g v).map (Seed.map vertex) := by
  have filt : ((g.PATHS.map ancestor).filter fun a => a.END==vertex v)=(g.PATHS.filter fun a => a.END==v).map ancestor :=
    filter_map_on _ _ _ _ (fun a ha => vertex_beq _ un (sup.2 _ ha).2 hv)
  simp only [Export.pool,graph,filt,List.map_cons,List.map_map]; rfl

private theorem seed_listed {g : Graph} (sup : GraphSupported g) {v a w} (hs : Seed.addressed a w ∈ seedsAt g v) : a∈g.NODES := by
  have mem := List.mem_eraseDups.mp hs
  simp only [Export.pool,List.mem_cons,List.mem_map] at mem
  rcases mem with h|⟨e,he,eq⟩
  · contradiction
  · cases eq; exact (sup.2 _ (List.mem_filter.mp he).1).1

private theorem seeds_map_deduction (g : Graph) (un : NumberUnique g) (sup : GraphSupported g) (v : Vertex) (hv : v∈g.NODES) :
    seedsAt (graph g) (vertex v)=(seedsAt g v).map (Seed.map vertex) := by
  unfold seedsAt;rw [pool_map g un sup v hv]
  apply dedup_map
  intro a ha b hb eq
  cases a <;> cases b
  case plain.plain => rfl
  case plain.addressed => contradiction
  case addressed.plain => contradiction
  case addressed.addressed u w z q =>
    obtain ⟨e,rfl⟩ := Seed.addressed.inj eq
    exact congrArg (fun x => Seed.addressed x w) ((vertex_injective _ un
      (seed_listed sup (List.mem_eraseDups.mpr ha)) (seed_listed sup (List.mem_eraseDups.mpr hb))).mp e)

private theorem intros_map (v : Vertex) (e : Deduction) :
    introductionRules (vertex v) (deduction e)=(introductionRules v e).map (Rule.map vertex) := by
  unfold introductionRules
  simp only [vertex_formula]
  cases v.FORMULA <;> dsimp [deduction,vertex] <;> split <;> rfl

private theorem map_with_seeds (p : Production) (ss : List (Seed Vertex)) :
    Export.withSeeds (p.map vertex) (ss.map (Seed.map vertex))=(Export.withSeeds p ss).map vertex := by cases p <;> rfl

private theorem entries_projection (g : Graph) (un : NumberUnique g) (sup : GraphSupported g) (v : Vertex) (hv : v∈g.NODES) :
    entriesAt true (graph g) (vertex v)=(entriesAt true g v).map entry := by
  let xs := Graph.neighborhood.incoming v g
  let seeds := seedsAt g v
  have filt : ((seeds.map (Seed.map vertex)).filter (· != .plain)) = (seeds.filter (· != .plain)).map (Seed.map vertex) :=
    filter_map_on _ _ _ _ (fun s _ => by cases s <;> rfl)
  have introEq : (xs.map deduction).flatMap (introductionRules (vertex v)) =
      (xs.flatMap (introductionRules v)).map (Rule.map vertex) := by
    simp only [List.flatMap_map,List.map_flatMap,Function.comp_def,intros_map]
  have elimEq : (xs.map deduction).flatMap (fun a => (xs.map deduction).map fun b => Rule.elim (portOf a) (portOf b) []) =
      (xs.flatMap fun a => xs.map fun b => Rule.elim (portOf a) (portOf b) []).map (Rule.map vertex) := by
    simp only [List.flatMap_map,List.map_flatMap,List.map_map,Function.comp_def];rfl
  unfold entriesAt
  rw [PastErasure.incoming g un sup v hv,seeds_map_deduction g un sup v hv]
  simp only [if_true,eq_self]
  change _ = _
  dsimp only [xs,seeds] at introEq elimEq filt
  rw [filt,introEq,elimEq,← List.map_append]
  simp only [List.map_cons,List.map_map,Function.comp_def,map_with_seeds];rfl

private theorem entry_listed {g : Graph} (sup : GraphSupported g) {v : Vertex} (hv : v∈g.NODES)
    {e : Vertex × Production} (he : e∈entriesAt true g v) : ProductionSupported g e.1 e.2 := by
  let xs := Graph.neighborhood.incoming v g
  have port (d : Deduction) (hd : d∈xs) : (portOf d).port∈g.NODES :=
    (sup.1 d (mem_incoming_mem_edges v g hd)).1
  have seed {u w} (h : Seed.addressed u w ∈ (seedsAt g v).filter (· != .plain)) := seed_listed sup (List.mem_filter.mp h).1
  obtain ⟨r,hr,rfl⟩ := List.mem_map.mp he
  rcases List.mem_cons.mp hr with rfl|hr
  · exact ⟨hv,by simp [Rule.inputs],fun _ _ h => seed_listed sup h⟩
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hr
  rcases List.mem_append.mp hp with hi|hel
  · obtain ⟨d,hd,hp⟩ := List.mem_flatMap.mp hi
    unfold introductionRules at hp
    split at hp <;> try contradiction
    split at hp <;> try contradiction
    simp only [List.mem_singleton] at hp;subst p
    exact ⟨hv,by simpa [Rule.inputs,Export.withSeeds] using port d hd,fun _ _ h => seed h⟩
  · obtain ⟨a,ha,hp⟩ := List.mem_flatMap.mp hel
    obtain ⟨b,hb,rfl⟩ := List.mem_map.mp hp
    exact ⟨hv,by simpa [Rule.inputs,Export.withSeeds] using And.intro (port a ha) (port b hb),fun _ _ h => seed h⟩

private theorem entry_projection (g : Graph) (un : NumberUnique g) (sup : GraphSupported g) (e : Vertex × Production) :
    e∈productions (graph g) ↔ e∈PastErasure.productionList (productions g) := by
  have xs : (graph g).NODES.flatMap (entriesAt true (graph g)) =
      (g.NODES.flatMap (entriesAt true g)).map entry := by
    change (g.NODES.map vertex).flatMap _=_
    simp only [List.flatMap_map,List.map_flatMap,Function.comp_def]
    apply List.flatMap_congr;intro v hv;exact entries_projection g un sup v hv
  have supported (p : Vertex × Production) (hp : p∈g.NODES.flatMap (entriesAt true g)) : ProductionSupported g p.1 p.2 := by
    obtain ⟨v,hv,he⟩ := List.mem_flatMap.mp hp
    exact entry_listed sup hv he
  simp only [productions,productionsWithSeeds,PastErasure.productionList,List.mem_filter,List.mem_eraseDups,xs,List.mem_map]
  constructor
  · rintro ⟨⟨p,hp,rfl⟩,ok⟩
    exact ⟨p,⟨hp,(guard g un sup p.1 p.2 (supported p hp)) ▸ ok⟩,rfl⟩
  · rintro ⟨p,⟨hp,ok⟩,rfl⟩
    exact ⟨⟨p,hp,rfl⟩,(guard g un sup p.1 p.2 (supported p hp)).symm ▸ ok⟩

private theorem projected_rows (g : Graph) (un : NumberUnique g) (sup : GraphSupported g)
    (v : Vertex) (hv : v∈g.NODES) (fuel : Nat) (r : Route) :
    r∈ProductionRows.evaluate (productions (graph g)) (graph g) fuel (vertex v) ↔ r∈ProductionRows.evaluate (productions g) g fuel v := by
  have ts : ProductionsSupported g (productions g) := by
    intro e he
    obtain ⟨z,hz,hh⟩ := List.mem_flatMap.mp (List.mem_eraseDups.mp (List.mem_filter.mp he).1)
    exact entry_listed sup hz hh
  rw [← PastErasure.evaluate g _ un sup ts fuel v hv]
  suffices h : ∀ x s, s∈ProductionRows.evaluate (productions (graph g)) (graph g) fuel x ↔
      s∈ProductionRows.evaluate (PastErasure.productionList (productions g)) (graph g) fuel x from h _ _
  induction fuel with
  | zero => intros;rfl
  | succ n ih =>
    intro x s
    change _ ∈ ProductionRows.step _ _ _ _ ↔ _ ∈ ProductionRows.step _ _ _ _
    rw [Export.productionList_step_setEq _ _ _ (entry_projection g un sup)]
    exact Export.step_prior_setEq _ _ _ _ ih _ _

open DLDS.Compression.HorizontalCompressionInput
open DLDS.Size.SharingFamily (graphCertificate)

theorem _root_.DLDS.Compression.compressPairwise_compact_valid (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    Valid (compressPairwiseCompact t) ∧ ∃ v, RootAt (compressPairwiseCompact t) v ∧ v.FORMULA=t.conclusion := by
  obtain ⟨valid,v,hr,form⟩ := compressPairwise_valid t wf closed
  obtain ⟨un,sup,_⟩ := compressPairwise_incidence t wf closed
  let g := compressPairwise t
  rw [compressPairwise_compact_projection t wf closed]
  have fuel : stdFuel (graph g)=stdFuel g := by simp [stdFuel,graph]
  constructor
  · refine ⟨(Compact.mixed_domain g un sup).trans valid.1,(PastErasure.leveled g).mpr valid.2.1,
      (Kernel.rootsB_iff ..).mpr ?_⟩
    intro x hx term
    obtain ⟨u,hu,rfl⟩ := List.mem_map.mp hx
    have term' : (Graph.neighborhood.outgoing u g).isEmpty=true := by
      rwa [PastErasure.outgoing g un sup u hu,List.isEmpty_map] at term
    obtain ⟨live,done⟩ := (Kernel.rootsB_iff ..).mp valid.2.2 u hu term'
    rw [show stdFuel (graph (compressPairwise t))=stdFuel g from fuel]
    obtain ⟨r,mem⟩ := List.exists_mem_of_ne_nil _ live
    exact ⟨List.ne_nil_of_mem ((projected_rows g un sup u hu _ r).mpr mem),
      fun s hs => done s ((projected_rows g un sup u hu _ s).mp hs)⟩
  · exact ⟨vertex v,⟨vertex_mem _ _ hr.1,by rw [PastErasure.outgoing g un sup v hr.1,hr.2];rfl⟩,form⟩

theorem _root_.DLDS.Compression.compress_compact_valid (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    Valid (compressCompact t) ∧ ∃ v, RootAt (compressCompact t) v ∧ v.FORMULA=t.conclusion := by
  by_cases rulesAccepted : accepted t (compressRules t) = true
  ·
    obtain ⟨valid,v,hr,form⟩ := compress_valid t wf closed
    obtain ⟨un,sup,_⟩ := compressed_incidence t wf closed
    let g := compress t
    rw [compact_projection t wf closed]
    have fuel : stdFuel (graph g)=stdFuel g := by simp [stdFuel,graph]
    constructor
    · refine ⟨(Compact.mixed_domain g un sup).trans valid.1,(PastErasure.leveled g).mpr valid.2.1,
        (Kernel.rootsB_iff ..).mpr ?_⟩
      intro x hx term
      obtain ⟨u,hu,rfl⟩ := List.mem_map.mp hx
      have term' : (Graph.neighborhood.outgoing u g).isEmpty=true := by
        rwa [PastErasure.outgoing g un sup u hu,List.isEmpty_map] at term
      obtain ⟨live,done⟩ := (Kernel.rootsB_iff ..).mp valid.2.2 u hu term'
      rw [show stdFuel (graph (compress t))=stdFuel g from fuel]
      obtain ⟨r,mem⟩ := List.exists_mem_of_ne_nil _ live
      exact ⟨List.ne_nil_of_mem ((projected_rows g un sup u hu _ r).mpr mem),
        fun s hs => done s ((projected_rows g un sup u hu _ s).mp hs)⟩
    · exact ⟨vertex v,⟨vertex_mem _ _ hr.1,by rw [PastErasure.outgoing g un sup v hr.1,hr.2];rfl⟩,form⟩
  · simp only [compressCompact, compress_eq_compressPairwise_of_not_accepted t rulesAccepted] at *
    exact compressPairwise_compact_valid t wf closed
theorem _root_.DLDS.Compression.compressPairwise_compact_routes_positions (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let g := compressPairwise t
    let h := compressPairwiseCompact t
    routeCount (graphCertificate h)=routeCount (graphCertificate g) ∧
      ∀ pos∈Positions.positions h, Positions.check (ProductionRows.kernel (productions h)) h (graphCertificate h) pos=true := by
  have hv := (_root_.DLDS.Compression.compressPairwise_compact_valid t wf closed).1
  have gv := (compressPairwise_valid t wf closed).1
  refine ⟨?_,_root_.DLDS.Size.SharingFamily.strict_checks hv⟩
  dsimp only
  unfold routeCount
  rw [complete_rows hv,complete_rows gv,compressPairwise_compact_projection t wf closed]
  let g := compressPairwise t
  have eqfuel : stdFuel (graph g)=stdFuel g := by simp [stdFuel,graph]
  obtain ⟨un,sup,_⟩ := compressPairwise_incidence t wf closed
  simp only [graph,List.map_map,Function.comp_def] at eqfuel ⊢
  apply congrArg List.sum
  apply List.map_congr_left
  intro v mem
  change (ProductionRows.evaluate (productions (graph g)) (graph g) (stdFuel (graph g)) (vertex v)).length=(ProductionRows.evaluate (productions g) g (stdFuel g) v).length
  rw [show stdFuel (graph g)=stdFuel g from eqfuel,AuthorizedRouteBounds.raw_length_eq_distinct,AuthorizedRouteBounds.raw_length_eq_distinct]
  apply congrArg Finset.card
  ext r
  simpa only [AuthorizedRouteBounds.routes,List.mem_toFinset] using projected_rows g un sup v mem (stdFuel g) r

theorem _root_.DLDS.Compression.compress_compact_routes_positions (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let g := compress t
    let h := compressCompact t
    routeCount (graphCertificate h)=routeCount (graphCertificate g) ∧
      ∀ pos∈Positions.positions h, Positions.check (ProductionRows.kernel (productions h)) h (graphCertificate h) pos=true := by
  by_cases rulesAccepted : accepted t (compressRules t) = true
  ·
    have hv := (_root_.DLDS.Compression.compress_compact_valid t wf closed).1
    have gv := (compress_valid t wf closed).1
    refine ⟨?_,_root_.DLDS.Size.SharingFamily.strict_checks hv⟩
    dsimp only
    unfold routeCount
    rw [complete_rows hv,complete_rows gv,compact_projection t wf closed]
    let g := compress t
    have eqfuel : stdFuel (graph g)=stdFuel g := by simp [stdFuel,graph]
    obtain ⟨un,sup,_⟩ := compressed_incidence t wf closed
    simp only [graph,List.map_map,Function.comp_def] at eqfuel ⊢
    apply congrArg List.sum
    apply List.map_congr_left
    intro v mem
    change (ProductionRows.evaluate (productions (graph g)) (graph g) (stdFuel (graph g)) (vertex v)).length=(ProductionRows.evaluate (productions g) g (stdFuel g) v).length
    rw [show stdFuel (graph g)=stdFuel g from eqfuel,AuthorizedRouteBounds.raw_length_eq_distinct,AuthorizedRouteBounds.raw_length_eq_distinct]
    apply congrArg Finset.card
    ext r
    simpa only [AuthorizedRouteBounds.routes,List.mem_toFinset] using projected_rows g un sup v mem (stdFuel g) r
  · simp only [compressCompact, compress_eq_compressPairwise_of_not_accepted t rulesAccepted] at *
    exact compressPairwise_compact_routes_positions t wf closed
end DLDS.Compression.ContractionScan
