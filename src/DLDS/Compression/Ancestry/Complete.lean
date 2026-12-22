import DLDS.Compression.Ancestry.Driver
import DLDS.Compression.SharingFamily.FamilyStructure.RootGeometry

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow
open DLDS.Compression.SharingFamily.Prefix (RootShape originalRoot root_level root_formula)
namespace DLDS.Compression.Ancestry.AncestrySchedule

theorem next_shape (root : Vertex) (phase : Phase) (s : State) (u v : Vertex) (name : String) (z : State)
    (prior : RootShape root s.graph) (zero : root.LEVEL=0) (same : u.LEVEL=v.LEVEL)
    (listed : u∈s.graph.NODES) (chosen : next phase s u v=some (name,z)) : RootShape root z.graph := by
  cases phase with
  | mue =>
    simp only [next] at chosen
    split at chosen
    · rename_i p hp
      split at chosen
      · cases chosen
        change RootShape root (DLDS.Compression.Contraction.rewrite s.graph u v p)
        exact DLDS.Compression.SharingFamily.Prefix.deduction_shape root s.graph u v p prior zero (DLDS.Flow.Fusion.matched_pair _ _ _ _ hp).2.2.1 same
      · contradiction
    · cases h : joint s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact DLDS.Compression.SharingFamily.Prefix.joint_shape root s u v out prior zero same listed h
  | mde => exact DLDS.Compression.SharingFamily.Prefix.next_shape root .mde s u v name z prior zero same listed chosen

theorem action_shape (root : Vertex) (phase : Phase) (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (prior : RootShape root s.graph) (zero : root.LEVEL=0) (same : u.LEVEL=v.LEVEL)
    (listed : u∈s.graph.NODES) (chosen : action phase s u v=some a) : RootShape root a.next.graph := by
  unfold action at chosen
  cases h : next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_shape root phase s u v name z prior zero same listed h
    · contradiction


end DLDS.Compression.Ancestry.AncestrySchedule
