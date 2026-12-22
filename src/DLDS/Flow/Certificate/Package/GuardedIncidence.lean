import DLDS.Flow.Certificate.Package.MovedRecords
import DLDS.Flow.Certificate.Package.RecordEndpoints
import DLDS.Size.Graph.GuardedBound

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Size.CompactProof

def listedRecords (d : Graph) : Prop :=
  d.EDGES.Nodup ∧ ∀ b ∈ d.PATHS, b.START ∈ d.NODES ∧ b.END ∈ d.NODES

theorem action_records (phase : Phase) (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (hu : u ∈ s.graph.NODES) (hv : v ∈ s.graph.NODES) (ne : u≠v) (lev : u.LEVEL=v.LEVEL)
    (prior : DLDS.Flow.PastErasure.GraphSupported s.graph) (chosen : DLDS.Compression.EmptyRoute.action phase s u v=some a) :
    listedRecords a.next.graph := by
  have paper (p : DLDS.Compression.Contraction.Plan) : listedRecords (DLDS.Compression.Ancestry.deduction s u v p).graph :=
    ⟨DLDS.Compression.SimpleFusion.rewrite_nodup ..,deduction_records s u v p hu ne prior⟩
  have base (ph : Phase) (h : DLDS.Compression.Ancestry.AncestrySchedule.action ph s u v=some a) : listedRecords a.next.graph := by
    cases ph with
    | mde => exact contracted_records s u v a hu ne lev prior h
    | mue =>
      unfold DLDS.Compression.Ancestry.AncestrySchedule.action at h
      cases hn : DLDS.Compression.Ancestry.AncestrySchedule.next .mue s u v with
      | none => simp [hn] at h
      | some out =>
        rcases out with ⟨name,z⟩
        simp only [hn,Bind.bind,Option.bind] at h
        split at h
        · cases h
          simp only [DLDS.Compression.Ancestry.AncestrySchedule.next] at hn
          split at hn
          · split at hn
            · cases hn; exact paper _
            · contradiction
          · cases hj : joint s u v with
            | none => simp [hj] at hn
            | some other => simp only [hj,Option.map_some,Option.some.injEq,Prod.mk.injEq] at hn
                            obtain ⟨_,rfl⟩ := hn
                            exact joint_records _ _ _ _ hj hu hv ne prior
        · contradiction
  cases hb : DLDS.Compression.GuardedContraction.action phase s u v with
  | some b =>
    simp only [DLDS.Compression.EmptyRoute.action,hb,Option.some.injEq] at chosen
    subst b
    cases phase with
    | mde => exact base _ hb
    | mue =>
      cases hm : DLDS.Compression.Contraction.plan s.graph u v with
      | error msg => simp only [DLDS.Compression.GuardedContraction.action,hm] at hb; exact base _ hb
      | ok p =>
        simp only [DLDS.Compression.GuardedContraction.action,hm] at hb
        split at hb
        · exact base _ hb
        · split at hb
          · cases hb; exact paper _
          · contradiction
  | none =>
    cases phase with
    | mde => simp [DLDS.Compression.EmptyRoute.action,hb] at chosen
    | mue =>
      cases hm : DLDS.Compression.EmptyRoute.plan s.graph u v with
      | error msg => simp [DLDS.Compression.EmptyRoute.action,hb,hm] at chosen
      | ok p =>
        simp only [DLDS.Compression.EmptyRoute.action,hb,hm] at chosen
        split at chosen
        · cases chosen; exact paper _
        · contradiction


end DLDS.Size.CompactProof
