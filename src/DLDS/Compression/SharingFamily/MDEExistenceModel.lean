import DLDS.Compression.Ancestry.Driver
import DLDS.Compression.SharingFamily.Coherence

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Existence


def Model (s : State) (u v : Vertex) (z : State) (l r : Deduction) : Prop :=
  z=mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r) ∧
  pureHyp s.graph u=true ∧ pureHyp s.graph v=true ∧
  l∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph u ∧ DLDS.Compression.MixedEliminationContraction.outgoing s.graph v=[r] ∧
  (u.COLLAPSED=false → DLDS.Compression.MixedEliminationContraction.outgoing s.graph u=[l])

set_option maxHeartbeats 800000 in
theorem prior_model (s : State) (u v : Vertex) (tag : DLDS.Compression.MdeTranscription.Rule) (d : Graph)
    (chosen : DLDS.Compression.MixedEliminationContraction.applyPair s.graph u v=some (tag,d)) :
    ∃l r,Model s u v (mdeState s u v d) l r := by
  unfold DLDS.Compression.MixedEliminationContraction.applyPair at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    refine ⟨_,_,rfl,?_,?_,?_,?_,?_⟩
    all_goals simp_all [Model,pureHyp]

set_option maxHeartbeats 800000 in
theorem extended_model (s : State) (u v : Vertex) (z : State)
    (chosen : mdeExtended s u v=some z) : ∃l r,Model s u v z l r := by
  unfold mdeExtended at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    refine ⟨_,_,rfl,?_,?_,?_,?_,?_⟩
    all_goals simp_all [Model]

theorem next_model (s : State) (u v : Vertex) (name : String) (z : State)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.next .mde s u v=some (name,z)) : ∃l r,Model s u v z l r := by
  simp only [DLDS.Compression.Ancestry.AncestrySchedule.next,DLDS.Compression.SharingFamily.next] at chosen
  split at chosen
  · rename_i tag d hd
    cases chosen
    exact prior_model s u v tag d hd
  · cases he : mdeExtended s u v with
    | none => simp [he] at chosen
    | some out =>
      simp only [he,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact extended_model s u v out he

theorem action_model (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action .mde s u v=some a) : ∃l r,Model s u v a.next l r := by
  unfold DLDS.Compression.Ancestry.AncestrySchedule.action at chosen
  cases hn : DLDS.Compression.Ancestry.AncestrySchedule.next .mde s u v with
  | none => simp [hn] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [hn,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_model s u v name z hn
    · contradiction


end DLDS.Compression.Ancestry.Existence
