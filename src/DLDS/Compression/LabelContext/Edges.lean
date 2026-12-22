import DLDS.Compression.LabelContext.Width
import DLDS.Flow.ColourClasses.CanonicalRewrite

 

open DLDS.Flow.Semantic DLDS.Compression.Fusion DLDS.Flow.GridCertificateSoundness DLDS.Size.ColourClasses
namespace DLDS.Size.LabelContext

theorem classes_product (d : Graph) (v : Vertex) :
    (outgoingClasses d v).card ≤ (targetsAt d v).card * (labelsAt d v).card := by
  rw [← Finset.card_product]
  apply Finset.card_le_card
  intro k hk
  obtain ⟨e,he,rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp hk)
  exact Finset.mem_product.mpr
    ⟨List.mem_toFinset.mpr (List.mem_map.mpr ⟨e,he,rfl⟩),
     List.mem_toFinset.mpr (List.mem_map.mpr ⟨e,he,rfl⟩)⟩

theorem rewritten_edges_at (d : Graph) (v : Vertex) :
    (_root_.DLDS.Compression.MixedEliminationContraction.outgoing (_root_.DLDS.Size.rewriteColours d) v).length ≤ (outgoingClasses d v).card := by
  have nodup : (_root_.DLDS.Size.rewriteColours d).EDGES.Nodup := DLDS.Flow.Semantic.List.eraseDups_nodup' _
  have localNodup : (_root_.DLDS.Compression.MixedEliminationContraction.outgoing (_root_.DLDS.Size.rewriteColours d) v).Nodup := nodup.filter _
  rw [← List.toFinset_card_of_nodup localNodup]
  have lift (e : Deduction) (he : e ∈ (_root_.DLDS.Compression.MixedEliminationContraction.outgoing (_root_.DLDS.Size.rewriteColours d) v).toFinset) :
      ∃ prior ∈ _root_.DLDS.Compression.MixedEliminationContraction.outgoing d v, rewriteEdge d prior = e := by
    obtain ⟨hm,st⟩ := List.mem_filter.mp (List.mem_toFinset.mp he)
    obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp hm)
    exact ⟨prior,List.mem_filter.mpr ⟨ho,st⟩,rfl⟩
  apply Finset.card_le_card_of_injOn key
  · intro e he
    obtain ⟨prior,ho,rfl⟩ := lift e he
    exact List.mem_toFinset.mpr (List.mem_map.mpr ⟨prior,ho,rfl⟩)
  · intro a ha b hb eq
    obtain ⟨x,hx,rfl⟩ := lift a ha
    obtain ⟨y,hy,rfl⟩ := lift b hb
    have xs : x.START = v := by simpa using (List.mem_filter.mp hx).2
    have ys : y.START = v := by simpa using (List.mem_filter.mp hy).2
    change key x = key y at eq
    have ht := congrArg Prod.fst eq
    have hl := congrArg Prod.snd eq
    change x.END = y.END at ht
    change x.DEPENDENCY = y.DEPENDENCY at hl
    simp only [rewriteEdge,xs,ys,eq,ht,hl]


abbrev formulaCount (t : DLDS.NaturalDeduction.Tree) := (DLDS.Compression.CoherentQuotient.vocabulary t).card


theorem rewritten_edges_total (t : DLDS.NaturalDeduction.Tree)
    (g : Graph) (labelBound : ∀ v, (labelsAt g v).card ≤ _root_.DLDS.Size.contextWidth t + 1)
    (sources : ∀ e ∈ g.EDGES, e.START ∈ g.NODES)
    (targets : ∀ v ∈ g.NODES, (targetsAt g v).card ≤ formulaCount t) :
    (_root_.DLDS.Size.rewriteColours g).EDGES.length ≤ (_root_.DLDS.Size.rewriteColours g).NODES.length * formulaCount t * (_root_.DLDS.Size.contextWidth t + 1) := by
  let d := _root_.DLDS.Size.rewriteColours g
  let b := formulaCount t * (_root_.DLDS.Size.contextWidth t + 1)
  have hd : d.EDGES.Nodup := DLDS.Flow.Semantic.List.eraseDups_nodup' _
  have estimate : d.EDGES.toFinset.card ≤ b * d.NODES.toFinset.card := by
    apply Finset.card_le_mul_card_image_of_maps_to (f := Deduction.START)
    · intro e he
      obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp (List.mem_toFinset.mp he))
      exact List.mem_toFinset.mpr (sources prior ho)
    · intro v hv
      have eq : (d.EDGES.toFinset.filter (fun e => e.START = v)) =
          (_root_.DLDS.Compression.MixedEliminationContraction.outgoing d v).toFinset := by ext; simp [_root_.DLDS.Compression.MixedEliminationContraction.outgoing]
      rw [eq]
      exact (List.toFinset_card_le _).trans ((rewritten_edges_at _ v).trans ((classes_product _ v).trans (Nat.mul_le_mul (targets v (List.mem_toFinset.mp hv)) (labelBound v))))
  rw [List.toFinset_card_of_nodup hd] at estimate
  exact (estimate.trans (Nat.mul_le_mul_left b (List.toFinset_card_le d.NODES))).trans_eq (by dsimp [b,d]; ac_rfl)


end DLDS.Size.LabelContext
