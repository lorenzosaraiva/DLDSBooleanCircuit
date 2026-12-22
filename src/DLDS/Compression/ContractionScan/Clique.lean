import DLDS.Compression.ContractionScan.Certificate

 

namespace DLDS.Compression.ContractionScan
open Fusion SharingFamily HorizontalCompressionInput DLDS.NaturalDeduction
open DLDS.Flow DLDS.Flow.Semantic DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Flow.Routes
open DLDS.Flow.OccurrenceCoverage DLDS.Flow.FullCoverage DLDS.Size DLDS.Size.CrossCertificate
open DLDS.Flow.CertificatePlacement
open DLDS.Size.SharingFamily (graphCertificate)
open DLDS.NonHamiltonicity.GraphProof.CliqueIsolate

private def carries (d : Graph) (f : Formula) := ∃ x ∈ d.NODES, x.FORMULA=f ∧ x.HYPOTHESIS=true

private theorem writer_carries {s z u v} (wr : Written s z u v) (hu : u∈s.graph.NODES)
    (ne : u≠v) (same : u.FORMULA=v.FORMULA) {f} (h : carries s.graph f) : carries z.graph f := by
  obtain ⟨x,hx,formula,mark⟩ := h
  have transfer {d y} (model : MergedNodes s.graph d u v y)
      (flag : (u.HYPOTHESIS=true ∨ v.HYPOTHESIS=true) → y.HYPOTHESIS=true) : carries d f := by
    refine ⟨_,(image_list model hu ne _).mpr ⟨x,hx,rfl⟩,?_⟩
    by_cases left : x=u
    · subst x; simp [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,model.formula,formula,flag (Or.inl mark)]
    by_cases right : x=v
    · subst x; simp [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,model.formula,same,formula,flag (Or.inr mark)]
    simp [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,left,right,formula,mark]
  cases wr with
  | deduction p => exact transfer (deduction_nodes_model _ _ _ _) (fun h => Bool.or_eq_true_iff.mpr h)
  | joint p e => exact (show carries (Fan.applyPlan s u v p).graph f from transfer (fan_nodes_model s u v p) (fun h => Bool.or_eq_true_iff.mpr h))
  | source l r => exact transfer (mde_nodes_model _ _ _ _ _) (fun _ => rfl)

private theorem compressPairwise_leaf_carries (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) :
    ∀ f∈hypothesisFormulas t,carries (compressPairwise t) f := by
  apply run_invariant (fun s => ∀ f∈hypothesisFormulas t,carries s.graph f) (trial t.conclusion) (initial t)
  · intro f hf
    obtain ⟨p,eq,leaf⟩ := leaf_of_member hf
    obtain ⟨_,entry,_⟩ := (initial_entries t).leaves p leaf
    obtain ⟨listed,_,_,form⟩ := owner_fields (initial_ownership t) p (s := initial t)
    have good := (Preservation.and_true.mp (List.all_eq_true.mp (initial_authorized t wf) _ entry)).2
    exact ⟨_,listed,form.trans eq,(Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp good).1).1⟩
  · intro ph s u v a pendingPair chosen prior f hf
    have pair := pending_pair _ _ _ _ pendingPair
    exact writer_carries (trial_writer chosen) pair.1 pair.2.2.1 pair.2.2.2.2 (prior f hf)

private theorem leaf_carries (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) :
    ∀ f∈hypothesisFormulas t,carries (compress t) f := by
  rw [compress_as_run]
  apply run_invariant (fun s => ∀ f∈hypothesisFormulas t,carries s.graph f) (selectedStep t) (initial t)
  · intro f hf
    obtain ⟨p,eq,leaf⟩ := leaf_of_member hf
    obtain ⟨_,entry,_⟩ := (initial_entries t).leaves p leaf
    obtain ⟨listed,_,_,form⟩ := owner_fields (initial_ownership t) p (s := initial t)
    have good := (Preservation.and_true.mp (List.all_eq_true.mp (initial_authorized t wf) _ entry)).2
    exact ⟨_,listed,form.trans eq,(Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp good).1).1⟩
  · intro ph s u v a pendingPair chosen prior f hf
    have pair := pending_pair _ _ _ _ pendingPair
    exact writer_carries (selected_writer chosen) pair.1 pair.2.2.1 pair.2.2.2.2 (prior f hf)

private theorem record {g : Graph} (valid : Valid g) {v p} (hv : v∈g.NODES)
    (r : p∈ProductionRows.evaluate (productions g) g (stdFuel g) v) :
    p.1.toFinset ∈ recordedContexts (graphCertificate g) := by
  apply stored_context_recorded (v:=v)
  apply List.mem_toFinset.mpr
  apply List.mem_map.mpr
  exact ⟨p,(Certificate.generated_stored _ _ valid.1 _ hv).symm ▸ r,rfl⟩

private theorem marked_route {g : Graph} (valid : Valid g) {v : Vertex}
    (hv : v ∈ g.NODES) (flag : v.HYPOTHESIS=true) : ({v.FORMULA} : Finset Formula) ∈ recordedContexts (graphCertificate g) := by
  let tb : _root_.DLDS.Flow.ProductionList := [(v,.hyp [.plain])]
  have selected : ProductionRows.Selected tb g v (.hyp [.plain]) := by
    simp [ProductionRows.Selected,tb,authorizedB,typedB,Rule.inputs,Rule.seeds,seedBoundB,flag]
  have generated : (normalizeDep [v.FORMULA],[])∈ProductionRows.evaluate tb g (stdFuel g) v :=
    (ProductionRows.mem_step_iff ..).mpr (.hyp selected (seed:=Seed.plain) (by simp))
  simpa only [normalize_set,List.toFinset_cons,List.toFinset_nil,Finset.insert_empty] using
    record valid hv (evaluate_subset_productions g valid.1 tb _ v hv generated)

theorem compressPairwise_leaf_route_bound (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    (hypothesisFormulas t).card+1 ≤ routeCount (graphCertificate (compressPairwise t)) := by
  classical
  let g := compressPairwise t
  let contexts := recordedContexts (graphCertificate g)
  obtain ⟨valid,v,root,_⟩ := compressPairwise_valid t wf closed
  have live := (Kernel.rootsB_iff ..).mp valid.2.2 v root.1 (List.isEmpty_iff.mpr root.2)
  obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ live.1
  have empty : ∅ ∈ contexts := by simpa only [(live.2 r hr).1,List.toFinset_nil] using record valid root.1 hr
  have sub : (hypothesisFormulas t).image (fun f => ({f} : Finset Formula)) ⊆ contexts.erase ∅ := by
    intro z hz
    obtain ⟨f,hf,rfl⟩ := Finset.mem_image.mp hz
    obtain ⟨v,hv,rfl,flag⟩ := compressPairwise_leaf_carries t wf f hf
    exact Finset.mem_erase.mpr ⟨by simp,marked_route valid hv flag⟩
  have inj : Function.Injective (fun f : Formula => ({f} : Finset Formula)) := fun _ _ h => Finset.singleton_injective h
  have count := Finset.card_le_card sub
  rw [Finset.card_image_of_injective _ inj] at count
  have erase := Finset.card_erase_add_one empty
  have total := recorded_le_routes (graphCertificate g)
  change contexts.card ≤ _ at total
  change _ ≤ routeCount (graphCertificate g)
  omega

theorem leaf_route_bound (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    (hypothesisFormulas t).card+1 ≤ routeCount (graphCertificate (compress t)) := by
  classical
  let g := compress t
  let contexts := recordedContexts (graphCertificate g)
  obtain ⟨valid,v,root,_⟩ := compress_valid t wf closed
  have live := (Kernel.rootsB_iff ..).mp valid.2.2 v root.1 (List.isEmpty_iff.mpr root.2)
  obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ live.1
  have empty : ∅ ∈ contexts := by simpa only [(live.2 r hr).1,List.toFinset_nil] using record valid root.1 hr
  have sub : (hypothesisFormulas t).image (fun f => ({f} : Finset Formula)) ⊆ contexts.erase ∅ := by
    intro z hz
    obtain ⟨f,hf,rfl⟩ := Finset.mem_image.mp hz
    obtain ⟨v,hv,rfl,flag⟩ := leaf_carries t wf f hf
    exact Finset.mem_erase.mpr ⟨by simp,marked_route valid hv flag⟩
  have inj : Function.Injective (fun f : Formula => ({f} : Finset Formula)) := fun _ _ h => Finset.singleton_injective h
  have count := Finset.card_le_card sub
  rw [Finset.card_image_of_injective _ inj] at count
  have erase := Finset.card_erase_add_one empty
  have total := recorded_le_routes (graphCertificate g)
  change contexts.card ≤ _ at total
  change _ ≤ routeCount (graphCertificate g)
  omega

theorem _root_.DLDS.NonHamiltonicity.GraphProof.CliqueIsolate.compressPairwise_route_lower_bound (k : Nat) :
    let t := DLDS.NonHamiltonicity.GraphProof.CliqueIsolate.tree k
    k*k*(k+1)+2 ≤ 2*routeCount (graphCertificate (compressPairwise t)) ∧
      (CoherentQuotient.vocabulary t).card ≤ 14*(k+3)^4 ∧ t.height ≤ 7*(k+3)^4+(k+4)^2+4 := by
  have leaves := compressPairwise_leaf_route_bound (DLDS.NonHamiltonicity.GraphProof.CliqueIsolate.tree k) (tree_formed k) (tree_closed k)
  have count := clique_repeat_count k
  have triangle := triangular_card k
  have double := Nat.mul_le_mul_left 2 count
  rw [←Nat.mul_assoc,Nat.mul_comm 2 k,Nat.mul_assoc,triangle] at double
  rw [← Nat.mul_assoc] at double
  exact ⟨by omega,vocabulary_bound k,height_bound k⟩

theorem _root_.DLDS.NonHamiltonicity.GraphProof.CliqueIsolate.compressed_route_lower_bound (k : Nat) :
    let t := DLDS.NonHamiltonicity.GraphProof.CliqueIsolate.tree k
    k*k*(k+1)+2 ≤ 2*routeCount (graphCertificate (compress t)) ∧
      (CoherentQuotient.vocabulary t).card ≤ 14*(k+3)^4 ∧ t.height ≤ 7*(k+3)^4+(k+4)^2+4 := by
  have leaves := leaf_route_bound (DLDS.NonHamiltonicity.GraphProof.CliqueIsolate.tree k) (tree_formed k) (tree_closed k)
  have count := clique_repeat_count k
  have triangle := triangular_card k
  have double := Nat.mul_le_mul_left 2 count
  rw [←Nat.mul_assoc,Nat.mul_comm 2 k,Nat.mul_assoc,triangle] at double
  rw [← Nat.mul_assoc] at double
  exact ⟨by omega,vocabulary_bound k,height_bound k⟩

end DLDS.Compression.ContractionScan
