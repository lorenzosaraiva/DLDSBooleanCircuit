import DLDS.Compression.ContractionScan.Certificate
 

namespace DLDS.Compression.ContractionScan
open DLDS.Size DLDS.Flow DLDS.Flow.Routes DLDS.Size.CompactProof HorizontalCompressionInput
open DLDS.Size.AuthorizedRouteBounds
open DLDS.Size.SharingFamily (graphCertificate)

private theorem compressPairwise_allowed_words (t : DLDS.NaturalDeduction.Tree) (w : ColourPath)
    (allowed : FlowSize.ResidualAllowed (compressPairwise t) w) : w∈wordsUpTo (2*t.nodeCount+1) (2*t.nodeCount) := by
  obtain ⟨lengths,letters⟩ := compressPairwise_letter_limits t
  obtain rfl | ⟨a,ha,suffix⟩ := allowed
  · apply words_member <;> simp
  · exact words_member _ _ _ (suffix.length_le.trans (lengths a ha))
      (fun c hc => Nat.lt_succ_of_le (letters a ha c (suffix.subset hc)))

private theorem allowed_words (t : DLDS.NaturalDeduction.Tree) (w : ColourPath)
    (allowed : FlowSize.ResidualAllowed (compress t) w) : w∈wordsUpTo (2*t.nodeCount+1) (2*t.nodeCount) := by
  obtain ⟨lengths,letters⟩ := letter_limits t
  obtain rfl | ⟨a,ha,suffix⟩ := allowed
  · apply words_member <;> simp
  · exact words_member _ _ _ (suffix.length_le.trans (lengths a ha))
      (fun c hc => Nat.lt_succ_of_le (letters a ha c (suffix.subset hc)))

private theorem bounded_row {g : Graph} {tb : _root_.DLDS.Flow.ProductionList} (wf : WellFormed g) (v : Vertex)
    (hv : v∈g.NODES) (n : Nat) (nodes : g.NODES.length≤n)
    (dictionary : ∀ w, FlowSize.ResidualAllowed g w → w ∈ wordsUpTo (2*n+1) (2*n)) :
    (_root_.DLDS.Compression.Output.evaluate tb g (stdFuel g) v).length ≤ 2^n*(2*n+2)^(2*n) := by
  classical
  let rs := routes tb g (stdFuel g) v
  let basis := (g.NODES.map Vertex.FORMULA).toFinset
  let words := wordsUpTo (2*n+1) (2*n)
  have fibres : ∀ w ∈ words, (rs.filter (fun p => p.2=w)).card ≤ basis.powerset.card := by
    intro w _
    apply Finset.card_le_card_of_injOn (fun (p : Route) => p.1.toFinset)
    · intro p hp
      have r := List.mem_toFinset.mp (Finset.mem_filter.mp hp).1
      exact Finset.mem_powerset.mpr (fun f hf => List.mem_toFinset.mpr
        ((route_fields tb g wf _ v hv p r).2.1 (List.mem_toFinset.mp hf)))
    · intro a ha b hb eq
      obtain ⟨ma,wa⟩ := Finset.mem_filter.mp ha
      obtain ⟨mb,wb⟩ := Finset.mem_filter.mp hb
      apply route_eq_of_same_set_word tb g _ v _ _ ma mb _ (wa.trans wb.symm)
      exact (depSetEq_eq_true_iff ..).mpr (fun f => by
        simpa only [List.mem_toFinset] using (show f∈a.1.toFinset ↔ f∈b.1.toFinset from by change a.1.toFinset = b.1.toFinset at eq; rw [eq]))
  rw [raw_length_eq_distinct]
  have mapped : ∀ x∈rs,x.2∈words := fun p hp => dictionary _ (route_fields tb g wf _ v hv p (List.mem_toFinset.mp hp)).2.2
  have cap := Finset.card_le_mul_card_image_of_maps_to (f:=fun p : Route => p.2) mapped _ fibres
  rw [Finset.card_powerset] at cap
  exact cap.trans (Nat.mul_le_mul (Nat.pow_le_pow_right (by decide)
    ((List.toFinset_card_le _).trans ((List.length_map ..).le.trans nodes))) (words_card ..))

theorem compressPairwise_complete_routes_input (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let n := t.nodeCount
    routeCount (graphCertificate (compressPairwise t)) ≤ n*2^n*(2*n+2)^(2*n) := by
  let g := compressPairwise t
  have pass := (compressPairwise_valid t wf closed).1
  have nodes : g.NODES.length≤t.nodeCount := (compressPairwise_nodes_le t).trans_eq (encodeNDTreeAt_nodes_length ..)
  dsimp only
  unfold routeCount
  rw [complete_rows pass,Nat.mul_assoc]
  simp only [List.map_map,Function.comp_def]
  exact (DLDS.Search.Circuit.sum_map_bound _ _ _ (fun v hv => bounded_row pass.1 v hv _ nodes (compressPairwise_allowed_words t))).trans
    (Nat.mul_le_mul_right _ nodes)

theorem complete_routes_input (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let n := t.nodeCount
    routeCount (graphCertificate (compress t)) ≤ n*2^n*(2*n+2)^(2*n) := by
  let g := compress t
  have pass := (compress_valid t wf closed).1
  have nodes : g.NODES.length≤t.nodeCount := (compress_nodes_le t).trans_eq (encodeNDTreeAt_nodes_length ..)
  dsimp only
  unfold routeCount
  rw [complete_rows pass,Nat.mul_assoc]
  simp only [List.map_map,Function.comp_def]
  exact (DLDS.Search.Circuit.sum_map_bound _ _ _ (fun v hv => bounded_row pass.1 v hv _ nodes (allowed_words t))).trans
    (Nat.mul_le_mul_right _ nodes)

end DLDS.Compression.ContractionScan
