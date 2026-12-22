import DLDS.Flow.Certificate.Package.WordColours

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
open DLDS.Flow.Compact (Colours)
namespace DLDS.Size.CompactProof
theorem selected_word_colours (phase : Phase) (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (n : Nat) (before : Colours s.graph n) (prior : wordColours s.graph n)
    (after : Colours a.next.graph (n+2)) (chosen : DLDS.Compression.EmptyRoute.action phase s u v=some a) :
    wordColours a.next.graph (n+2) := by
  have paper (p : DLDS.Compression.Contraction.Plan) (hp : DLDS.Compression.Contraction.plan s.graph u v=.ok p) :
      wordColours (DLDS.Compression.Ancestry.deduction s u v p).graph (n+2) :=
    deduction_word_colours s u v p n before prior (DLDS.Compression.DistinctUses.deduction_plan_colours _ _ _ _ _ before hp)
  have base (ph : Phase) (h : DLDS.Compression.Ancestry.AncestrySchedule.action ph s u v=some a) : wordColours a.next.graph (n+2) := by
    cases ph with
    | mde =>
      obtain ⟨l,r,model⟩ := DLDS.Compression.Ancestry.Existence.action_model s u v a h
      rw [model.1]
      exact moved_word_colours s u v l r n prior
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
          · rename_i p hp
            split at hn
            · cases hn; exact paper _ hp
            · contradiction
          · cases hj : joint s u v with
            | none => simp [hj] at hn
            | some other =>
              simp only [hj,Option.map_some,Option.some.injEq,Prod.mk.injEq] at hn
              obtain ⟨_,rfl⟩ := hn
              apply realized_word_colours _ _ _ after
              simp only [joint,Bind.bind,Option.bind] at hj
              cases hp : DLDS.Compression.Fan.plan s u v with
              | error msg => simp [hp,Except.toOption] at hj
              | ok p =>
                simp only [hp,Except.toOption] at hj
                repeat' first | contradiction | split at hj | dsimp at hj
                all_goals cases hj; apply DLDS.Compression.Ancestry.recolour_realized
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
          · cases hb; exact paper _ hm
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
        · cases chosen
          exact deduction_word_colours _ _ _ _ _ before prior (DLDS.Compression.DistinctUses.empty_plan_colours _ _ _ _ _ before hm)
        · contradiction


end DLDS.Size.CompactProof
