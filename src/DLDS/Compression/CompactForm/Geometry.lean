import DLDS.Compression.ContractionScan.PackageSize
import DLDS.Compression.CompactForm.Incidence

 

namespace DLDS.Compression

def compressPairwiseCompact (t : DLDS.NaturalDeduction.Tree) : Graph :=
  DLDS.Flow.Compact.graphOf (compressPairwise t)

/-- The compressed proof with vertex histories erased and repeated ancestor records removed. -/
def compressCompact (t : DLDS.NaturalDeduction.Tree) : Graph :=
  DLDS.Flow.Compact.graphOf (compress t)

end DLDS.Compression

namespace DLDS.Compression.ContractionScan
open Fusion SharingFamily HorizontalCompressionInput DLDS.Flow DLDS.Flow.PastErasure
open DLDS.Flow.OccurrenceCoverage DLDS.Flow.AuthorizedPlacement DLDS.Flow.CertificatePlacement
open DLDS.Size DLDS.Size.CompactProof DLDS.Flow.GridCertificateSoundness

theorem compressPairwise_ownership (t : DLDS.NaturalDeduction.Tree) : Ownership t (compressPairwise t) := by
  apply run_invariant (fun s => Ownership t s.graph) (trial t.conclusion) (initial t) (initial_ownership t)
  intro ph s u v a hp chosen prior
  obtain ⟨_,y,model,_⟩ := writer_entries (trial_writer chosen)
  obtain ⟨hu,hv,ne,lev,form⟩ := pending_pair _ _ _ _ hp
  exact image_ownership model t prior hu hv ne lev form

theorem compressed_ownership (t : DLDS.NaturalDeduction.Tree) : Ownership t (compress t) := by
  rw [compress_as_run]
  apply run_invariant (fun s => Ownership t s.graph) (selectedStep t) (initial t) (initial_ownership t)
  intro ph s u v a hp chosen prior
  obtain ⟨_,y,model,_⟩ := writer_entries (selected_writer chosen)
  obtain ⟨hu,hv,ne,lev,form⟩ := pending_pair _ _ _ _ hp
  exact image_ownership model t prior hu hv ne lev form

private theorem writer_nodup {s z u v} (h : Written s z u v) : z.graph.PATHS.Nodup := by
  cases h <;> exact DLDS.Flow.Semantic.List.eraseDups_nodup' _

theorem compressPairwise_incidence (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    NumberUnique (compressPairwise t) ∧ GraphSupported (compressPairwise t) ∧ (compressPairwise t).PATHS.Nodup := by
  let I := fun s : State => GraphSupported s.graph ∧ s.graph.PATHS.Nodup
  have start : I (initial t) :=
    ⟨⟨domain_endpoints _ (tree_valid t wf closed).1,by intro a ha; contradiction⟩,List.nodup_nil⟩
  have inv := run_invariant I (trial t.conclusion) (initial t) start (by
    intro ph s u v a hp chosen before
    obtain ⟨hu,hv,ne,lev,_⟩ := pending_pair _ _ _ _ hp
    obtain ⟨act,check,_⟩ := trial_origin chosen
    have listed : ∀ b ∈ a.next.graph.PATHS, b.START ∈ a.next.graph.NODES ∧ b.END ∈ a.next.graph.NODES := by
      rcases act with action|separate
      · exact (action_records ph s u v a hu hv ne lev before.1 action).2
      · obtain ⟨p,_,eq⟩ := separate_writer separate
        rw [eq]; exact deduction_records s u v p hu ne before.1
    refine ⟨⟨domain_endpoints _ ((validB_iff _).mp check).1,listed⟩,?_⟩
    exact writer_nodup (trial_writer chosen))
  exact ⟨fun u hu v hv eq => (compressPairwise_ownership t).unique u hu v hv u.NUMBER (Or.inl rfl) (Or.inl eq.symm),inv⟩

theorem compressed_incidence (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    NumberUnique (compress t) ∧ GraphSupported (compress t) ∧ (compress t).PATHS.Nodup := by
  let I := fun s : State => GraphSupported s.graph ∧ s.graph.PATHS.Nodup
  have start : I (initial t) :=
    ⟨⟨domain_endpoints _ (tree_valid t wf closed).1,by intro a ha; contradiction⟩,List.nodup_nil⟩
  have inv := run_invariant I (selectedStep t) (initial t) start (by
    intro ph s u v a hp chosen before
    obtain ⟨hu,hv,ne,lev,form⟩ := pending_pair _ _ _ _ hp
    have act := selected_origin chosen
    have listed : ∀ b ∈ a.next.graph.PATHS, b.START ∈ a.next.graph.NODES ∧ b.END ∈ a.next.graph.NODES := by
      rcases act with action|separate
      · exact (action_records ph s u v a hu hv ne lev before.1 action).2
      · obtain ⟨p,_,eq⟩ := separate_writer separate
        rw [eq]; exact deduction_records s u v p hu ne before.1
    refine ⟨⟨selected_attached before.1.1 hu ne lev form chosen,listed⟩,?_⟩
    exact writer_nodup (selected_writer chosen))
  exact ⟨fun u hu v hv eq => (compressed_ownership t).unique u hu v hv u.NUMBER (Or.inl rfl) (Or.inl eq.symm),by rw [compress_as_run]; exact inv⟩

theorem compressPairwise_compact_projection (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    compressPairwiseCompact t = PastErasure.graph (compressPairwise t) := by
  obtain ⟨unique,support,nd⟩ := compressPairwise_incidence t wf closed
  have mapped := nd.map_on (f:=PastErasure.ancestor) (fun a ha b hb => ancestor_injective _ unique
    (support.2 a ha).1 (support.2 a ha).2 (support.2 b hb).1 (support.2 b hb).2)
  have same {α : Type} [DecidableEq α] (l : List α) (n : l.Nodup) : l.eraseDups=l := by
    induction l with
    | nil => rfl
    | cons x xs ih =>
      rw [List.eraseDups_cons, List.filter_eq_self.mpr (fun y hy => by simpa using (fun eq => n.notMem (eq ▸ hy) : y≠x)), ih n.of_cons]
  change Graph.dlds _ _ ((compressPairwise t).PATHS.map ancestor).eraseDups = _
  rw [same _ mapped]
  rfl

theorem compact_projection (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    compressCompact t = PastErasure.graph (compress t) := by
  obtain ⟨unique,support,nd⟩ := compressed_incidence t wf closed
  have mapped := nd.map_on (f:=PastErasure.ancestor) (fun a ha b hb => ancestor_injective _ unique
    (support.2 a ha).1 (support.2 a ha).2 (support.2 b hb).1 (support.2 b hb).2)
  have same {α : Type} [DecidableEq α] (l : List α) (n : l.Nodup) : l.eraseDups=l := by
    induction l with
    | nil => rfl
    | cons x xs ih =>
      rw [List.eraseDups_cons, List.filter_eq_self.mpr (fun y hy => by simpa using (fun eq => n.notMem (eq ▸ hy) : y≠x)), ih n.of_cons]
  change Graph.dlds _ _ ((compress t).PATHS.map ancestor).eraseDups = _
  rw [same _ mapped]
  rfl

theorem _root_.DLDS.Compression.compressPairwise_compact_counts (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let g := compressPairwise t
    let h := compressPairwiseCompact t
    h.NODES.length=g.NODES.length ∧ h.EDGES.length=g.EDGES.length ∧ h.PATHS.length=g.PATHS.length := by
  dsimp only
  rw [compressPairwise_compact_projection t wf closed]
  simp [PastErasure.graph]

theorem _root_.DLDS.Compression.compress_compact_counts (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let g := compress t
    let h := compressCompact t
    h.NODES.length=g.NODES.length ∧ h.EDGES.length=g.EDGES.length ∧ h.PATHS.length=g.PATHS.length := by
  by_cases rulesAccepted : accepted t (compressRules t) = true
  ·
    dsimp only
    rw [compact_projection t wf closed]
    simp [PastErasure.graph]
  · simp only [compressCompact, compress_eq_compressPairwise_of_not_accepted t rulesAccepted] at *
    exact compressPairwise_compact_counts t wf closed
theorem compressPairwise_compact_height_vertices (t : DLDS.NaturalDeduction.Tree) :
    t.height+1 ≤ (compressPairwiseCompact t).NODES.length := by
  let g := compressPairwise t
  have levels : Finset.range (t.height+1) ⊆ (g.NODES.map Vertex.LEVEL).toFinset := by
    intro n hn
    obtain ⟨p,hp⟩ := present_depth t n (by have := Finset.mem_range.mp hn; omega)
    obtain ⟨v,hv,_,lv,_⟩ := (compressPairwise_ownership t).assigned p
    exact List.mem_toFinset.mpr (List.mem_map.mpr ⟨v,hv,lv.trans hp⟩)
  have c := (Finset.card_le_card levels).trans (List.toFinset_card_le _)
  simpa only [Finset.card_range,List.length_map,compressPairwiseCompact,Compact.graphOf,Compact.records,PastErasure.graph,g] using c

theorem compact_height_vertices (t : DLDS.NaturalDeduction.Tree) :
    t.height+1 ≤ (compressCompact t).NODES.length := by
  let g := compress t
  have levels : Finset.range (t.height+1) ⊆ (g.NODES.map Vertex.LEVEL).toFinset := by
    intro n hn
    obtain ⟨p,hp⟩ := present_depth t n (by have := Finset.mem_range.mp hn; omega)
    obtain ⟨v,hv,_,lv,_⟩ := (compressed_ownership t).assigned p
    exact List.mem_toFinset.mpr (List.mem_map.mpr ⟨v,hv,lv.trans hp⟩)
  have c := (Finset.card_le_card levels).trans (List.toFinset_card_le _)
  simpa only [Finset.card_range,List.length_map,compressCompact,Compact.graphOf,Compact.records,PastErasure.graph,g] using c

theorem compressPairwise_number_bits (t : DLDS.NaturalDeduction.Tree) (x : Vertex) (hx : x∈(compressPairwise t).NODES) :
    x.NUMBER.size ≤ t.height+1 := by
  let P := fun s : State => ∀ v∈s.graph.NODES,∀ n, Owns v n → n≤t.nodeCount
  have inv := run_invariant P (trial t.conclusion) (initial t) (by
    intro v hv n h
    obtain eq|past := h
    · have upper := (encodeNDTreeAt_node_number_bounds (tree:=t) (level:=0) (next:=1) hv).2
      omega
    · rw [encodeNDTreeAt_nodes_past_empty t 0 1 v hv] at past; contradiction) (by
    intro ph s u v a hp chosen old z hz n owned
    obtain ⟨hu,hv,ne,_,_⟩ := pending_pair _ _ _ _ hp
    obtain ⟨_,y,model,_⟩ := writer_entries (trial_writer chosen)
    obtain ⟨x,hx,rfl⟩ := (image_list model hu ne z).mp hz
    obtain ⟨x,hx,h,_⟩ := image_origin model hu hv x hx n owned
    exact old x hx n h)
  have upper := inv x hx x.NUMBER (Or.inl rfl)
  have binary := PastErasure.tree_binary_bound t
  exact Nat.size_le.mpr (by omega)

theorem compressed_number_bits (t : DLDS.NaturalDeduction.Tree) (x : Vertex) (hx : x∈(compress t).NODES) :
    x.NUMBER.size ≤ t.height+1 := by
  rw [compress_as_run] at hx
  let P := fun s : State => ∀ v∈s.graph.NODES,∀ n, Owns v n → n≤t.nodeCount
  have inv := run_invariant P (selectedStep t) (initial t) (by
    intro v hv n h
    obtain eq|past := h
    · have upper := (encodeNDTreeAt_node_number_bounds (tree:=t) (level:=0) (next:=1) hv).2
      omega
    · rw [encodeNDTreeAt_nodes_past_empty t 0 1 v hv] at past; contradiction) (by
    intro ph s u v a hp chosen old z hz n owned
    obtain ⟨hu,hv,ne,_,_⟩ := pending_pair _ _ _ _ hp
    obtain ⟨_,y,model,_⟩ := writer_entries (selected_writer chosen)
    obtain ⟨x,hx,rfl⟩ := (image_list model hu ne z).mp hz
    obtain ⟨x,hx,h,_⟩ := image_origin model hu hv x hx n owned
    exact old x hx n h)
  have upper := inv x hx x.NUMBER (Or.inl rfl)
  have binary := PastErasure.tree_binary_bound t
  exact Nat.size_le.mpr (by omega)

end DLDS.Compression.ContractionScan
