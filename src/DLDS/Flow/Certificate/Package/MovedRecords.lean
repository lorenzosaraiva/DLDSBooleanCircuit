import DLDS.Compression.Ancestry.Driver
import DLDS.Compression.Ancestry.MDE
import DLDS.Compression.SharingFamily.FamilyStructure.PreservationMDE

 

open DLDS.Flow.Semantic DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Size.CompactProof

theorem moved_records (s : State) (u v : Vertex) (l r : Deduction)
    (hu : u ∈ s.graph.NODES) (ne : u ≠ v) (same : u.LEVEL=v.LEVEL)
    (prior : DLDS.Flow.PastErasure.GraphSupported s.graph)
    (noStart : ∀ a ∈ s.graph.PATHS, a.START≠u ∧ a.START≠v)
    (hl : l.END ∈ s.graph.NODES) (hr : r.END ∈ s.graph.NODES)
    (ll : l.END.LEVEL+1=u.LEVEL) (rl : r.END.LEVEL+1=v.LEVEL) :
    let z := mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)
    ∀ a ∈ z.graph.PATHS, a.START ∈ z.graph.NODES ∧ a.END ∈ z.graph.NODES := by
  let z := mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)
  have mapped (x : Vertex) (hx : x ∈ s.graph.NODES) : mdeLoc u v x ∈ z.graph.NODES :=
    DLDS.Compression.SharingFamily.Preservation.mde_node _ _ _ _ _ _ hu ne hx
  have fixedL : mdeLoc u v l.END=l.END := by
    apply _root_.DLDS.Compression.Ancestry.Uniform.mde_fixed <;> intro eq <;> have := congrArg Vertex.LEVEL eq <;> omega
  have fixedR : mdeLoc u v r.END=r.END := by
    apply _root_.DLDS.Compression.Ancestry.Uniform.mde_fixed <;> intro eq <;> have := congrArg Vertex.LEVEL eq <;> omega
  dsimp only []
  intro a ha
  simp only [mdeState,List.mem_eraseDups,List.mem_append,List.mem_map,DLDS.Compression.MixedEliminationContraction.rewrite] at ha
  rcases ha with ⟨b,hb,rfl⟩|⟨b,hb,rfl⟩
  · have fixedPoint := _root_.DLDS.Compression.Ancestry.Uniform.mde_fixed u v b.START (noStart b hb).1 (noStart b hb).2
    unfold DLDS.Compression.MixedEliminationContraction.rewriteAncestor
    split
    · exact ⟨fixedPoint ▸ mapped _ (prior.2 b hb).1, fixedR ▸ mapped _ hr⟩
    · split
      · exact ⟨fixedPoint ▸ mapped _ (prior.2 b hb).1, fixedL ▸ mapped _ hl⟩
      · exact ⟨mapped _ (prior.2 b hb).1,mapped _ (prior.2 b hb).2⟩
  · exact ⟨mapped _ (prior.2 b hb).1,mapped _ (prior.2 b hb).2⟩

set_option maxHeartbeats 1600000
theorem contracted_records (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (hu : u ∈ s.graph.NODES) (ne : u ≠ v) (same : u.LEVEL=v.LEVEL)
    (prior : DLDS.Flow.PastErasure.GraphSupported s.graph) (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action .mde s u v=some a) :
    a.next.graph.EDGES.Nodup ∧ ∀ b ∈ a.next.graph.PATHS, b.START ∈ a.next.graph.NODES ∧ b.END ∈ a.next.graph.NODES := by
  let good := fun (z : State) => z.graph.EDGES.Nodup ∧ ∀ b ∈ z.graph.PATHS, b.START ∈ z.graph.NODES ∧ b.END ∈ z.graph.NODES
  have ordinary (tag : DLDS.Compression.MdeTranscription.Rule) (d : Graph) (h : DLDS.Compression.MixedEliminationContraction.applyPair s.graph u v=some (tag,d)) :
      good (mdeState s u v d) := by
    unfold DLDS.Compression.MixedEliminationContraction.applyPair at h
    repeat' first | contradiction | split at h | dsimp at h
    all_goals
      cases h
      refine ⟨DLDS.Flow.Semantic.List.eraseDups_nodup' _,moved_records s u v _ _ hu ne same prior ?_ ?_ ?_ ?_ ?_⟩
      all_goals simp_all [DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge]
  have extended (z : State) (h : mdeExtended s u v=some z) : good z := by
    unfold mdeExtended at h
    repeat' first | contradiction | split at h | dsimp at h
    all_goals
      cases h
      refine ⟨DLDS.Flow.Semantic.List.eraseDups_nodup' _,moved_records s u v _ _ hu ne same prior ?_ ?_ ?_ ?_ ?_⟩
      all_goals simp_all [DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge]
  unfold DLDS.Compression.Ancestry.AncestrySchedule.action at chosen
  cases hn : DLDS.Compression.Ancestry.AncestrySchedule.next .mde s u v with
  | none => simp [hn] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [hn,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen
      simp only [DLDS.Compression.Ancestry.AncestrySchedule.next,DLDS.Compression.SharingFamily.next] at hn
      split at hn
      · cases hn; apply ordinary; assumption
      · cases he : mdeExtended s u v with
        | none => simp [he] at hn
        | some other => simp only [he,Option.map_some,Option.some.injEq,Prod.mk.injEq] at hn
                        obtain ⟨_,rfl⟩ := hn
                        exact extended _ he
    · contradiction
end DLDS.Size.CompactProof
