import DLDS.Compression.Ancestry.Driver
import DLDS.Compression.Ancestry.Fan
import DLDS.Compression.Ancestry.MDE
import DLDS.Compression.SharingFamily.FamilyStructure.TransitionGeometry

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.AuthorizedColourWalk
namespace DLDS.Compression.Ancestry

theorem realized_fit {d : Graph} (levels : _root_.DLDS.Flow.UnitLevels d) (realized : Realized d) :
    DLDS.Flow.WordFit d := by
  intro a ha
  have bound := DLDS.Flow.AuthorizedColourWalk.level levels (realized a ha)
  omega

theorem joint_realized (s : State) (u v : Vertex) (z : State)
    (chosen : joint s u v=some z) : Realized z.graph := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error message => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact recolour_realized _ _

namespace AncestrySchedule

theorem next_paths (phase : Phase) (s : State) (u v : Vertex) (name : String) (z : State)
    (same : u.LEVEL=v.LEVEL) (levels : _root_.DLDS.Flow.UnitLevels s.graph) (before : Realized s.graph)
    (chosen : next phase s u v=some (name,z)) : _root_.DLDS.Flow.UnitLevels z.graph ∧ Realized z.graph := by
  cases phase with
  | mue =>
    simp only [next] at chosen
    split at chosen
    · rename_i p hp
      split at chosen
      · cases chosen
        refine ⟨?_,deduction_realized s u v p before hp⟩
        exact DLDS.Compression.ContractionAlgebra.rewrite_levels _ _ _ _ (DLDS.Flow.Fusion.matched_boundary _ _ _ _ hp) levels
      · contradiction
    · cases h : joint s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact ⟨(DLDS.Compression.SharingFamily.Prefix.joint_geometry s u v out same levels h).1,joint_realized s u v out h⟩
  | mde =>
    simp only [next,DLDS.Compression.SharingFamily.next] at chosen
    split at chosen
    · rename_i tag d hp
      cases chosen
      exact ⟨(DLDS.Compression.SharingFamily.Prefix.prior_mde_geometry s u v tag d same levels (realized_fit levels before) hp).1,
        prior_mde_realized s u v tag d before same hp⟩
    · cases h : mdeExtended s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact ⟨(DLDS.Compression.SharingFamily.Prefix.extended_geometry s u v out same levels (realized_fit levels before) h).1,
          extended_mde_realized s u v out before same h⟩

theorem action_paths (phase : Phase) (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (same : u.LEVEL=v.LEVEL) (levels : _root_.DLDS.Flow.UnitLevels s.graph) (before : Realized s.graph)
    (chosen : action phase s u v=some a) : _root_.DLDS.Flow.UnitLevels a.next.graph ∧ Realized a.next.graph := by
  unfold action at chosen
  cases h : next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_paths phase s u v name z same levels before h
    · contradiction


theorem initial_realized (k : Nat) : Realized (initial k).graph := by
  intro a ha
  change a∈(DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph (DLDS.Size.SharingFamily.tree k)).PATHS at ha
  rw [DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph_paths] at ha
  contradiction


end AncestrySchedule
end DLDS.Compression.Ancestry
