import DLDS.Compression.SharingFamily.Uniform.Endpoint
import DLDS.Compression.SharingPaths.WalkSparsity

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.Ancestry DLDS.Compression.Ancestry.Uniform
namespace DLDS.Size.SharingPaths

theorem location_equal_cases {d : Graph} {u v x y : Vertex}
    (numbers : (d.NODES.map Vertex.NUMBER).Nodup) (hu : u∈d.NODES)
    (hx : x∈d.NODES) (hy : y∈d.NODES)
    (same : location u v x = location u v y) :
    x=y ∨ (x=u ∨ x=v) ∧ (y=u ∨ y=v) := by
  have fresh := DLDS.Compression.ContractionAlgebra.replacement_not_prior d u v numbers hu
  by_cases left : x=u ∨ x=v
  · by_cases right : y=u ∨ y=v
    · exact Or.inr ⟨left,right⟩
    · rw [location_point,if_pos left,location_point,if_neg right] at same
      exact False.elim (fresh (same.symm ▸ hy))
  · by_cases right : y=u ∨ y=v
    · rw [location_point,if_neg left,location_point,if_pos right] at same
      exact False.elim (fresh (same ▸ hx))
    · rw [location_point,if_neg left,location_point,if_neg right] at same
      exact Or.inl same

theorem incoming_peers_collapse {d target : Graph} {u v : Vertex}
    {change : Deduction → Deduction}
    (mapping : CollapseMap d target u v (DLDS.Compression.Contraction.replacement u v) (location u v) change)
    (attached : DLDS.Compression.SimpleFusion.Attached d)
    (numbers : (d.NODES.map Vertex.NUMBER).Nodup) (hu : u∈d.NODES)
    (before : IncomingPeers d)
    (updatedInputs : ∀ e∈d.EDGES, (e.END=u ∨ e.END=v) →
      ∃ f∈d.EDGES, (f.END=u ∨ f.END=v) ∧
        location u v f.START ≠ location u v e.START ∧ f.START.FORMULA=e.START.FORMULA)
    (preserveZero : ∀ e∈d.EDGES, e.START.COLLAPSED=true → e.COLOUR=0 →
      (change e).COLOUR=0)
    (commonZero : ∀ e∈d.EDGES, ∀ f∈d.EDGES, e.END=f.END →
      e.START≠f.START → (e.START=u ∨ e.START=v) → (f.START=u ∨ f.START=v) →
      (change e).COLOUR=0) :
    IncomingPeers target := by
  intro out hout targetFlag bad
  obtain ⟨e,he,rfl⟩ := mapping.edges out hout
  by_cases selectedTarget : e.END=u ∨ e.END=v
  · obtain ⟨f,hf,other,ne,formula⟩ := updatedInputs e he selectedTarget
    refine ⟨change f,mapping.member f hf,?_,?_,?_⟩
    · rw [mapping.finish,mapping.finish,location_point,location_point,
        if_pos other,if_pos selectedTarget]
    · simpa only [mapping.start] using ne
    · simpa only [mapping.start,mapping.formula] using formula
  · have targetFixed : location u v e.END=e.END := by
      rw [location_point,if_neg selectedTarget]
    have priorFlag : e.END.COLLAPSED=true := by simpa only [mapping.finish,targetFixed] using targetFlag
    have priorBad : e.START.COLLAPSED=false ∨ e.COLOUR≠0 := by
      by_contra absent
      have flags : e.START.COLLAPSED=true := by
        cases h : e.START.COLLAPSED with
        | true => rfl
        | false => exact False.elim (absent (Or.inl h))
      have colour : e.COLOUR=0 := by
        by_contra ne
        exact absent (Or.inr ne)
      rcases bad with flag | positive
      · have kept := mapping.collapsed_forward flags
        simp only [mapping.start,kept] at flag
        contradiction
      · exact positive (preserveZero e he flags colour)
    obtain ⟨f,hf,ends,ne,formula⟩ := before e he priorFlag priorBad
    have distinct : location u v f.START≠location u v e.START := by
      intro eq
      rcases location_equal_cases numbers hu (attached f hf).1 (attached e he).1 eq with same | both
      · exact ne same
      · have flag : (change e).START.COLLAPSED=true := by
          rw [mapping.start,location_point,if_pos both.2]
          exact mapping.collapsed
        have zero := commonZero e he f hf ends.symm ne.symm both.2 both.1
        rcases bad with fresh | positive
        · simp_all
        · exact positive zero
    exact ⟨change f,mapping.member f hf,by rw [mapping.finish,mapping.finish,ends],
      by simpa only [mapping.start] using distinct,
      by simpa only [mapping.start,mapping.formula] using formula⟩

end DLDS.Size.SharingPaths
