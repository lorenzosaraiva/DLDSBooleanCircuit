import DLDS.Compression.ContractionScan.Certificate
 

namespace DLDS.Compression.ContractionScan
open Fusion SharingFamily HorizontalCompressionInput DLDS.Flow.OccurrenceCoverage
open DLDS.Flow.AuthorizedPlacement DLDS.Encoding.BitCost DLDS.Size

def identifiers (g : Graph) := g.NODES.flatMap fun v => v.NUMBER :: v.PAST

private theorem mem_identifiers (g : Graph) (n : Nat) :
    n ∈ identifiers g ↔ ∃ v ∈ g.NODES, Owns v n := by
  simp only [identifiers,List.mem_flatMap,List.mem_cons,Owns]
  simp only [eq_comm]

theorem compressPairwise_input_numbers_preserved (t : DLDS.NaturalDeduction.Tree) :
    (ndTreeToGraph t).NODES.map Vertex.NUMBER ⊆ identifiers (compressPairwise t) := by
  let P := fun s : State => (ndTreeToGraph t).NODES.map Vertex.NUMBER ⊆ identifiers s.graph
  apply run_invariant P (trial t.conclusion) (initial t)
  · intro n hn
    obtain ⟨v,hv,rfl⟩ := List.mem_map.mp hn
    exact (mem_identifiers ..).mpr ⟨v,hv,Or.inl rfl⟩
  · intro ph s u v a hp chosen prior n hn
    obtain ⟨x,hx,own⟩ := (mem_identifiers ..).mp (prior hn)
    obtain ⟨_,z,model,_⟩ := writer_entries (trial_writer chosen)
    have pair := pending_pair ph s.graph u v hp
    exact (mem_identifiers ..).mpr ⟨_,(image_list model pair.1 pair.2.2.1 _).mpr ⟨x,hx,rfl⟩,owns_image model x n own⟩

theorem input_numbers_preserved (t : DLDS.NaturalDeduction.Tree) :
    (ndTreeToGraph t).NODES.map Vertex.NUMBER ⊆ identifiers (compress t) := by
  rw [compress_as_run]
  let P := fun s : State => (ndTreeToGraph t).NODES.map Vertex.NUMBER ⊆ identifiers s.graph
  apply run_invariant P (selectedStep t) (initial t)
  · intro n hn
    obtain ⟨v,hv,rfl⟩ := List.mem_map.mp hn
    exact (mem_identifiers ..).mpr ⟨v,hv,Or.inl rfl⟩
  · intro ph s u v a hp chosen prior n hn
    obtain ⟨x,hx,own⟩ := (mem_identifiers ..).mp (prior hn)
    obtain ⟨_,z,model,_⟩ := writer_entries (selected_writer chosen)
    have pair := pending_pair ph s.graph u v hp
    exact (mem_identifiers ..).mpr ⟨_,(image_list model pair.1 pair.2.2.1 _).mpr ⟨x,hx,rfl⟩,owns_image model x n own⟩

private theorem count_past (xs : List Nat) : xs.length ≤ (xs.map Cost.numeral).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.length_cons,List.map_cons,List.sum_cons,Cost.numeral]
    omega

private theorem identifiers_le_bits (g : Graph) : (identifiers g).length ≤ Cost.graph g := by
  have vertex (v : Vertex) : (v.NUMBER::v.PAST).length ≤ Cost.vertex v := by
    have le := count_past v.PAST
    simp only [List.length_cons,Cost.vertex,Cost.list,Cost.numeral]
    omega
  have total : (identifiers g).length ≤ (g.NODES.map Cost.vertex).sum := by
    unfold identifiers
    induction g.NODES with
    | nil => rfl
    | cons v vs ih =>
      simp only [List.flatMap_cons,List.length_append,List.map_cons,List.sum_cons]
      exact Nat.add_le_add (vertex v) ih
  unfold Cost.graph Cost.list
  omega

theorem compressPairwise_input_nodes_le_identifiers (t : DLDS.NaturalDeduction.Tree) :
    t.nodeCount ≤ (identifiers (compressPairwise t)).length := by
  let xs := (ndTreeToGraph t).NODES.map Vertex.NUMBER
  have nd : xs.Nodup := encodeNDTreeAt_node_numbers_nodup t 0 1
  have size : xs.length=t.nodeCount := (List.length_map ..).trans (encodeNDTreeAt_nodes_length ..)
  rw [←size,←List.toFinset_card_of_nodup nd]
  exact (Finset.card_le_card (show xs.toFinset ⊆ (identifiers (compressPairwise t)).toFinset from fun _ hn => List.mem_toFinset.mpr (compressPairwise_input_numbers_preserved t (List.mem_toFinset.mp hn)))).trans
    (List.toFinset_card_le _)

/-- History fields retain all original vertex numbers, including those of removed vertices. -/
theorem input_nodes_le_identifiers (t : DLDS.NaturalDeduction.Tree) :
    t.nodeCount ≤ (identifiers (compress t)).length := by
  let xs := (ndTreeToGraph t).NODES.map Vertex.NUMBER
  have nd : xs.Nodup := encodeNDTreeAt_node_numbers_nodup t 0 1
  have size : xs.length=t.nodeCount := (List.length_map ..).trans (encodeNDTreeAt_nodes_length ..)
  rw [←size,←List.toFinset_card_of_nodup nd]
  exact (Finset.card_le_card (show xs.toFinset ⊆ (identifiers (compress t)).toFinset from fun _ hn => List.mem_toFinset.mpr (input_numbers_preserved t (List.mem_toFinset.mp hn)))).trans
    (List.toFinset_card_le _)

theorem compressPairwise_input_nodes_le_graph_bits (t : DLDS.NaturalDeduction.Tree) :
    t.nodeCount ≤ Cost.graph (compressPairwise t) :=
  (compressPairwise_input_nodes_le_identifiers t).trans (identifiers_le_bits _)

theorem input_nodes_le_graph_bits (t : DLDS.NaturalDeduction.Tree) :
    t.nodeCount ≤ Cost.graph (compress t) :=
  (input_nodes_le_identifiers t).trans (identifiers_le_bits _)

theorem compressPairwise_sharing_graph_bits_exponential (k : Nat) :
    2^k ≤ Cost.graph (compressPairwise (DLDS.Size.SharingFamily.tree k)) :=
  (SharingChain.input_exponential k).trans (compressPairwise_input_nodes_le_graph_bits _)

theorem sharing_graph_bits_exponential (k : Nat) :
    2^k ≤ Cost.graph (compress (DLDS.Size.SharingFamily.tree k)) :=
  (SharingChain.input_exponential k).trans (input_nodes_le_graph_bits _)

set_option maxRecDepth 10000 in
set_option exponentiation.threshold 2048 in
theorem compressPairwise_raw_graph_exceeds_compact_budget :
    let t := DLDS.Size.SharingFamily.tree 1024
    let g := compressPairwise t
    DLDS.Size.SharingFamily.graphCertificateBound 1024 < graphCertificateBits g (DLDS.Size.SharingFamily.graphCertificate g) := by
  have h : DLDS.Size.SharingFamily.graphCertificateBound 1024 < 2^1024 := by norm_num [DLDS.Size.SharingFamily.graphCertificateBound, _root_.DLDS.Flow.Compact.nodeBudget, _root_.DLDS.Size.SharingChain.sparseAncestryBound, _root_.DLDS.Size.SharingChain.sparseRouteBound, CoherentQuotient.familyF, DLDS.Size.PackageBounds.bitBound, DLDS.Size.CompactProof.dependencyBits, DLDS.Size.CompactProof.residualBits, DLDS.Size.CompactProof.identifierBits]
  have lower := compressPairwise_sharing_graph_bits_exponential 1024
  dsimp only
  rw [graphCertificateBits,graph_length]
  omega

set_option maxRecDepth 10000 in
set_option exponentiation.threshold 2048 in
theorem raw_graph_exceeds_compact_budget :
    let t := DLDS.Size.SharingFamily.tree 1024
    let g := compress t
    DLDS.Size.SharingFamily.graphCertificateBound 1024 < graphCertificateBits g (DLDS.Size.SharingFamily.graphCertificate g) := by
  have h : DLDS.Size.SharingFamily.graphCertificateBound 1024 < 2^1024 := by norm_num [DLDS.Size.SharingFamily.graphCertificateBound, _root_.DLDS.Flow.Compact.nodeBudget, _root_.DLDS.Size.SharingChain.sparseAncestryBound, _root_.DLDS.Size.SharingChain.sparseRouteBound, CoherentQuotient.familyF, DLDS.Size.PackageBounds.bitBound, DLDS.Size.CompactProof.dependencyBits, DLDS.Size.CompactProof.residualBits, DLDS.Size.CompactProof.identifierBits]
  have lower := sharing_graph_bits_exponential 1024
  dsimp only
  rw [graphCertificateBits,graph_length]
  omega

end DLDS.Compression.ContractionScan
