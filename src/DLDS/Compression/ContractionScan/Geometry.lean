import DLDS.Compression.ContractionScan.Independence
import DLDS.Compression.SharingPaths.StrictCertificate

 

namespace DLDS.Compression.ContractionScan
open Fusion SharingFamily DLDS.Size DLDS.Flow DLDS.Flow.Semantic
open HorizontalCompressionInput DLDS.Flow.ProductionFlow DLDS.Size.CrossCertificate
open DLDS.Size.LabelContext DLDS.Size.GraphSymbolSize

theorem separate_writer {s u v z} (h : DistinctUses.plan s u v = .ok z) :
    ∃ p, DistinctUses.distinctPlan s.graph u v = .ok p ∧ z = Ancestry.deduction s u v p := by
  cases sh : DistinctUses.hasSharedAndSeparateConsumers s.graph u v <;>
    cases hp : DistinctUses.distinctPlan s.graph u v <;>
    simp [DistinctUses.plan,sh,hp,Bind.bind,Except.bind,pure,Except.pure] at h
  exact ⟨_,rfl,h.symm⟩

theorem compressPairwise_output_supported (t : DLDS.NaturalDeduction.Tree) : Supported t (compressPairwise t) := by
  apply run_invariant (fun s => Supported t s.graph) (trial t.conclusion) (initial t) (initial_supported t)
  intro ph s u v a hp chosen prior
  have pair := pending_pair ph s.graph u v hp
  obtain ordinary | separate := (trial_origin chosen).1
  · exact empty_action_supported prior pair.2.2.1 pair.2.2.2.1 pair.2.2.2.2 ordinary
  · obtain ⟨p,plan,next⟩ := separate_writer separate
    rw [next]
    exact deduction_supported prior pair.2.2.2.1 pair.2.2.2.2 (distinct_prepared plan)

theorem output_supported (t : DLDS.NaturalDeduction.Tree) : Supported t (compress t) := by
  rw [compress_as_run]
  apply run_invariant (fun s => Supported t s.graph) (selectedStep t) (initial t) (initial_supported t)
  intro ph s u v a hp chosen prior
  have pair := pending_pair ph s.graph u v hp
  obtain ordinary | separate := selected_origin chosen
  · exact empty_action_supported prior pair.2.2.1 pair.2.2.2.1 pair.2.2.2.2 ordinary
  · obtain ⟨p,plan,next⟩ := separate_writer separate
    rw [next]
    exact deduction_supported prior pair.2.2.2.1 pair.2.2.2.2 (distinct_prepared plan)

theorem _root_.DLDS.Compression.compressPairwise_edge_context (t : DLDS.NaturalDeduction.Tree) (e : Deduction)
    (he : e ∈ (compressPairwise t).EDGES) : e.DEPENDENCY=[] ∨ ∃ p : Ports t,
      depth t p=e.START.LEVEL ∧ (treeSpec t).formula p=e.START.FORMULA ∧
      DLDS.Flow.normalizeDep (DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.subtree t p).dependencies=e.DEPENDENCY := by
  simpa only [LabelContext.Origin,placement_depth,zero_add,placement_formula] using compressPairwise_output_supported t e he

theorem _root_.DLDS.Compression.compress_edge_context (t : DLDS.NaturalDeduction.Tree) (e : Deduction)
    (he : e ∈ (compress t).EDGES) : e.DEPENDENCY=[] ∨ ∃ p : Ports t,
      depth t p=e.START.LEVEL ∧ (treeSpec t).formula p=e.START.FORMULA ∧
      DLDS.Flow.normalizeDep (DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.subtree t p).dependencies=e.DEPENDENCY := by
  by_cases rulesAccepted : accepted t (compressRules t) = true
  ·
    simpa only [LabelContext.Origin,placement_depth,zero_add,placement_formula] using output_supported t e he
  · simp only [compress_eq_compressPairwise_of_not_accepted t rulesAccepted] at *
    exact compressPairwise_edge_context t e he
theorem _root_.DLDS.Compression.compressPairwise_labels_bound (t : DLDS.NaturalDeduction.Tree) (v : Vertex) :
    (labelsAt (compressPairwise t) v).card ≤ contextWidth t + 1 := labels_bounded (compressPairwise_output_supported t) v

theorem _root_.DLDS.Compression.compress_labels_bound (t : DLDS.NaturalDeduction.Tree) (v : Vertex) :
    (labelsAt (compress t) v).card ≤ contextWidth t + 1 := by
  by_cases rulesAccepted : accepted t (compressRules t) = true
  ·
    exact labels_bounded (output_supported t) v
  · simp only [compress_eq_compressPairwise_of_not_accepted t rulesAccepted] at *
    exact compressPairwise_labels_bound t v
theorem _root_.DLDS.Compression.compressPairwise_labels_and_filtered_dependencies (t : DLDS.NaturalDeduction.Tree) (v : Vertex) :
    let g := compressPairwise t
    (labelsAt g v).card ≤ contextWidth t + 1 ∧
      (dependencySets (Certificate.row (Witness.filtered (Witness.originalKeep t) (productions g) g) v)).card ≤ contextWidth t :=
  ⟨compressPairwise_labels_bound t v,(filtered_dependency_bound t _ _ v).trans (ContextCertificate.original_contexts_width t v)⟩

theorem _root_.DLDS.Compression.compress_labels_and_filtered_dependencies (t : DLDS.NaturalDeduction.Tree) (v : Vertex) :
    let g := compress t
    (labelsAt g v).card ≤ contextWidth t + 1 ∧
      (dependencySets (Certificate.row (Witness.filtered (Witness.originalKeep t) (productions g) g) v)).card ≤ contextWidth t := by
  by_cases rulesAccepted : accepted t (compressRules t) = true
  ·
    exact ⟨compress_labels_bound t v,(filtered_dependency_bound t _ _ v).trans (ContextCertificate.original_contexts_width t v)⟩
  · simp only [compress_eq_compressPairwise_of_not_accepted t rulesAccepted] at *
    exact compressPairwise_labels_and_filtered_dependencies t v
theorem compressPairwise_output_dimensions (t : DLDS.NaturalDeduction.Tree) :
    h (compressPairwise t) ≤ t.height ∧ m (compressPairwise t) ≤ (CoherentQuotient.vocabulary t).card := by
  apply run_invariant (fun s => h s.graph ≤ t.height ∧ m s.graph ≤ (CoherentQuotient.vocabulary t).card)
    (trial t.conclusion) (initial t) (initial_parameters t)
  intro ph s u v a _ success before
  have dims : h a.next.graph ≤ h s.graph ∧ m a.next.graph ≤ m s.graph := by
    obtain act | sep := (trial_origin success).1
    · exact parameters_of_shapeKeys _ _ (empty_action_shapeKeys ph s u v a act)
    · exact DistinctUses.plan_parameters s u v a.next sep
  exact ⟨dims.1.trans before.1,dims.2.trans before.2⟩

theorem output_dimensions (t : DLDS.NaturalDeduction.Tree) :
    h (compress t) ≤ t.height ∧ m (compress t) ≤ (CoherentQuotient.vocabulary t).card := by
  rw [compress_as_run]
  apply run_invariant (fun s => h s.graph ≤ t.height ∧ m s.graph ≤ (CoherentQuotient.vocabulary t).card)
    (selectedStep t) (initial t) (initial_parameters t)
  intro ph s u v a _ success before
  have dims : h a.next.graph ≤ h s.graph ∧ m a.next.graph ≤ m s.graph := by
    obtain act | sep := selected_origin success
    · exact parameters_of_shapeKeys _ _ (empty_action_shapeKeys ph s u v a act)
    · exact DistinctUses.plan_parameters s u v a.next sep
  exact ⟨dims.1.trans before.1,dims.2.trans before.2⟩

theorem compressPairwise_colour_budget (t : DLDS.NaturalDeduction.Tree) :
    Compact.Colours (compressPairwise t) (2*(t.nodeCount-(compressPairwise t).NODES.length)) := by
  let I := fun s : State => s.graph.NODES.length ≤ t.nodeCount ∧ Compact.Colours s.graph (2*(t.nodeCount-s.graph.NODES.length))
  have start : I (initial t) := by
    have eq : (initial t).graph.NODES.length=t.nodeCount := encodeNDTreeAt_nodes_length .. 
    refine ⟨eq.le,?_⟩
    intro e he
    have zero := ndTreeToGraph_edges_colour_zero t e he
    omega
  refine (run_invariant I (trial t.conclusion) (initial t) start ?_).2
  intro ph s u v a hp selected prior
  obtain ⟨nodes,palette⟩ := prior
  have smaller := a.decreases
  have pair := pending_pair ph s.graph u v hp
  have next : Compact.Colours a.next.graph (2*(t.nodeCount-s.graph.NODES.length)+2) := by
    obtain act | sep := (trial_origin selected).1
    · exact DistinctUses.empty_action_colours ph s u v a _ pair.2.2.1 pair.2.2.2.2 palette act
    · exact DistinctUses.plan_colours s u v a.next _ palette sep
  refine ⟨smaller.le.trans nodes,fun e he => (next e he).trans ?_⟩
  omega

theorem colour_budget (t : DLDS.NaturalDeduction.Tree) :
    Compact.Colours (compress t) (2*(t.nodeCount-(compress t).NODES.length)) := by
  rw [compress_as_run]
  let I := fun s : State => s.graph.NODES.length ≤ t.nodeCount ∧ Compact.Colours s.graph (2*(t.nodeCount-s.graph.NODES.length))
  have start : I (initial t) := by
    have eq : (initial t).graph.NODES.length=t.nodeCount := encodeNDTreeAt_nodes_length .. 
    refine ⟨eq.le,?_⟩
    intro e he
    have zero := ndTreeToGraph_edges_colour_zero t e he
    omega
  refine (run_invariant I (selectedStep t) (initial t) start ?_).2
  intro ph s u v a hp selected prior
  obtain ⟨nodes,palette⟩ := prior
  have smaller := a.decreases
  have pair := pending_pair ph s.graph u v hp
  have next : Compact.Colours a.next.graph (2*(t.nodeCount-s.graph.NODES.length)+2) := by
    obtain act | sep := selected_origin selected
    · exact DistinctUses.empty_action_colours ph s u v a _ pair.2.2.1 pair.2.2.2.2 palette act
    · exact DistinctUses.plan_colours s u v a.next _ palette sep
  refine ⟨smaller.le.trans nodes,fun e he => (next e he).trans ?_⟩
  omega

theorem _root_.DLDS.Compression.compressPairwise_colour_height_bound (t : DLDS.NaturalDeduction.Tree) :
    Compact.Colours (compressPairwise t) (AncestralBounds.heightColourBound t.height) := by
  intro e he
  have ec := compressPairwise_colour_budget t e he
  have sz := _root_.DLDS.Flow.PastErasure.tree_binary_bound t
  unfold AncestralBounds.heightColourBound
  rw [show t.height+2=(t.height+1)+1 by omega,pow_succ]
  omega

theorem _root_.DLDS.Compression.compress_colour_height_bound (t : DLDS.NaturalDeduction.Tree) :
    Compact.Colours (compress t) (AncestralBounds.heightColourBound t.height) := by
  by_cases rulesAccepted : accepted t (compressRules t) = true
  ·
    intro e he
    have ec := colour_budget t e he
    have sz := _root_.DLDS.Flow.PastErasure.tree_binary_bound t
    unfold AncestralBounds.heightColourBound
    rw [show t.height+2=(t.height+1)+1 by omega,pow_succ]
    omega
  · simp only [compress_eq_compressPairwise_of_not_accepted t rulesAccepted] at *
    exact compressPairwise_colour_height_bound t
end DLDS.Compression.ContractionScan

namespace DLDS.Compression.ContractionScan
open DLDS.Size DLDS.Size.LabelContext DLDS.Size.ColouredGraphSize DLDS.Size.GraphSymbolSize
theorem _root_.DLDS.Compression.compressPairwise_rewritten_size (t : DLDS.NaturalDeduction.Tree) (multiplicity : Nat)
    (nodes : (compressPairwise t).NODES.length ≤ (t.height+1)*formulaCount t)
    (sources : ∀ e ∈ (compressPairwise t).EDGES, e.START ∈ (compressPairwise t).NODES)
    (targets : ∀ v ∈ (compressPairwise t).NODES, (targetsAt (compressPairwise t) v).card ≤ formulaCount t)
    (anc : ∀ a ∈ (DLDS.Size.rewriteColours (compressPairwise t)).PATHS, a.START ∈ (DLDS.Size.rewriteColours (compressPairwise t)).NODES ∧ a.END ∈ (DLDS.Size.rewriteColours (compressPairwise t)).NODES)
    (words : wmax (DLDS.Size.rewriteColours (compressPairwise t)) ≤ t.height)
    (mult : PathMultiplicity (DLDS.Size.rewriteColours (compressPairwise t)) multiplicity) :
    _root_.DLDS.Size.graphSize (DLDS.Size.rewriteColours (compressPairwise t)) ≤ sizePolynomial (formulaCount t) t.height (_root_.DLDS.Size.contextWidth t) multiplicity :=
  supported_rewritten_size t multiplicity _ (compressPairwise_labels_bound t) (ContractionScan.compressPairwise_output_dimensions t).2 nodes sources targets anc words mult

theorem _root_.DLDS.Compression.compress_rewritten_size (t : DLDS.NaturalDeduction.Tree) (multiplicity : Nat)
    (nodes : (compress t).NODES.length ≤ (t.height+1)*formulaCount t)
    (sources : ∀ e ∈ (compress t).EDGES, e.START ∈ (compress t).NODES)
    (targets : ∀ v ∈ (compress t).NODES, (targetsAt (compress t) v).card ≤ formulaCount t)
    (anc : ∀ a ∈ (DLDS.Size.rewriteColours (compress t)).PATHS, a.START ∈ (DLDS.Size.rewriteColours (compress t)).NODES ∧ a.END ∈ (DLDS.Size.rewriteColours (compress t)).NODES)
    (words : wmax (DLDS.Size.rewriteColours (compress t)) ≤ t.height)
    (mult : PathMultiplicity (DLDS.Size.rewriteColours (compress t)) multiplicity) :
    _root_.DLDS.Size.graphSize (DLDS.Size.rewriteColours (compress t)) ≤ sizePolynomial (formulaCount t) t.height (_root_.DLDS.Size.contextWidth t) multiplicity := by
  by_cases rulesAccepted : accepted t (compressRules t) = true
  ·
    exact supported_rewritten_size t multiplicity _ (compress_labels_bound t) (ContractionScan.output_dimensions t).2 nodes sources targets anc words mult
  · simp only [compress_eq_compressPairwise_of_not_accepted t rulesAccepted] at *
    exact compressPairwise_rewritten_size t multiplicity nodes sources targets anc words mult
end DLDS.Compression.ContractionScan
