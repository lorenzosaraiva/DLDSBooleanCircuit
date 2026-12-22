import DLDS.NonHamiltonicity.GraphProof.EmptyProof

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.Flow.FlowBranchingGridBridge

private theorem every_encoded_node (t : DLDS.NaturalDeduction.Tree) (level next : Nat) (d : _root_.Graph)
    (wf : t.wellFormedB=true) (fuel : Nat) (deep : t.height < fuel)
    (inside : ∀ x∈(encodeNDTreeAt t level next).nodes, x∈d.NODES)
    (incoming : ∀ x∈(encodeNDTreeAt t level next).nodes,
      Graph.neighborhood.incoming x d = Graph.neighborhood.incoming x (encodedGraphAt t level next))
    (P : Vertex → Prop)
    (atRoot : ∀ (s : DLDS.NaturalDeduction.Tree) (l k : Nat), s.wellFormedB=true → s.height < fuel →
      (∀ x∈(encodeNDTreeAt s l k).nodes, x∈d.NODES) →
      (∀ x∈(encodeNDTreeAt s l k).nodes,
        Graph.neighborhood.incoming x d = Graph.neighborhood.incoming x (encodedGraphAt s l k)) →
      P (encodeNDTreeAt s l k).root) :
    ∀ x∈(encodeNDTreeAt t level next).nodes, P x := by
  induction t generalizing level next with
  | hyp a =>
    intro x hx
    obtain rfl := List.mem_singleton.mp hx
    exact atRoot _ _ _ wf deep inside incoming
  | intro a b s ih =>
    intro x hx
    rcases List.mem_cons.mp hx with atTop | below
    · exact atTop ▸ atRoot _ _ _ wf deep inside incoming
    · have wf' := (Bool.and_eq_true_iff.mp wf).1
      have depth : s.height < fuel := by simp only [DLDS.NaturalDeduction.Tree.height] at deep; omega
      exact ih _ _ wf' depth (fun y hy => inside y (List.mem_cons_of_mem _ hy))
        (fun y hy => (incoming y (List.mem_cons_of_mem _ hy)).trans
          (encodeNDTreeAt_intro_child_incoming a b s level next hy)) x below
  | elim a b s u ihs ihu =>
    intro x hx
    rcases List.mem_cons.mp hx with atTop | below
    · exact atTop ▸ atRoot _ _ _ wf deep inside incoming
    · simp only [DLDS.NaturalDeduction.Tree.wellFormedB, Bool.and_eq_true] at wf
      simp only [DLDS.NaturalDeduction.Tree.height] at deep
      rcases List.mem_append.mp below with left | right
      · exact ihs _ _ wf.1.1.1 (by omega)
          (fun y hy => inside y (List.mem_cons_of_mem _ (List.mem_append_left _ hy)))
          (fun y hy => (incoming y (List.mem_cons_of_mem _ (List.mem_append_left _ hy))).trans
            (encodeNDTreeAt_elim_major_incoming a b s u level next hy)) x left
      · exact ihu _ _ wf.1.1.2 (by omega)
          (fun y hy => inside y (List.mem_cons_of_mem _ (List.mem_append_right _ hy)))
          (fun y hy => (incoming y (List.mem_cons_of_mem _ (List.mem_append_right _ hy))).trans
            (encodeNDTreeAt_elim_minor_incoming a b s u level next hy)) x right

private theorem root_shape (t : DLDS.NaturalDeduction.Tree) (l k : Nat) (d : _root_.Graph) (wf : t.wellFormedB=true)
    (incoming : Graph.neighborhood.incoming (encodeNDTreeAt t l k).root d =
      Graph.neighborhood.incoming (encodeNDTreeAt t l k).root (encodedGraphAt t l k)) :
    DLDS.Flow.OnGraph.multiIntroShapeB d (encodeNDTreeAt t l k).root = false := by
  apply Bool.eq_false_iff.mpr
  intro shape
  obtain ⟨first, last, formula, _, _, count, starts⟩ := DLDS.Flow.MultiIntroInclude.shape_facts _ _ shape
  rw [incoming] at count starts
  unfold encodedGraphAt at count starts
  cases t with
  | hyp a => simp at count
  | intro a b s => simp at count
  | elim a b s u =>
    rw [encodeNDTreeAt_elim_root_incoming] at starts
    have bad := starts _ List.mem_cons_self
    change (encodeNDTreeAt s (l+1) (k+1)).root.FORMULA=last at bad
    rw [encodeNDTreeAt_root_formula] at bad
    simp only [DLDS.NaturalDeduction.Tree.wellFormedB, Bool.and_eq_true, beq_iff_eq] at wf
    change b=first >> last at formula
    rw [wf.1.2, formula] at bad
    have impossible := congrArg DLDS.Encoding.BitCost.formulaNodes bad
    simp only [DLDS.Encoding.BitCost.formulaNodes] at impossible
    omega

theorem encoded_route_rows (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) :
    let d := ndTreeToGraph t
    ∀ v ∈ d.NODES, v.PAST=[] ∧ DLDS.Flow.OnGraph.multiIntroShapeB d v=false ∧
      ∃ dep : Dep, DLDS.Flow.SingleIntroductionReference.Guarded.routes d (stdFuel d) v = [(dep, [])] ∧
        dep.Nodup ∧ ∀ f∈dep, f∈DLDS.Compression.CoherentQuotient.vocabulary t := by
  let d := ndTreeToGraph t
  apply every_encoded_node t 0 1 d wf (stdFuel d) _ (fun _ h => h) (fun _ _ => rfl)
  · intro s l k formed deep inside inc
    refine ⟨encodeNDTreeAt_root_past .., root_shape _ _ _ d formed
        (inc _ (encodeNDTreeAt_root_mem_nodes ..)), _root_.DLDS.Flow.normalizeDep s.dependencies,
      DLDS.Flow.ValidOnGraph.Tree.routes_in_context s l k d formed rfl inc deep, ?_, ?_⟩
    · exact (normalizeDep_canonical _).1
    · intro f hf
      obtain ⟨v,listed,rfl⟩ := DLDS.Compression.CoherentQuotient.dependencies_supported s l k f
        ((mem_normalizeDep ..).mp hf)
      exact List.mem_toFinset.mpr (List.mem_map.mpr ⟨v,inside v listed,rfl⟩)
  · have := _root_.DLDS.Flow.Semantic.BranchingGrid.NDTree.height_le_nodeCount t
    change t.height < (encodeNDTreeAt t 0 1).nodes.length+1
    rw [encodeNDTreeAt_nodes_length]
    omega

end DLDS.NonHamiltonicity
