import DLDS.Compression.Ancestry.Complete
import DLDS.Compression.Ancestry.Invariant
import DLDS.Compression.SharingFamily.Uniform.Rule

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow
open DLDS.Compression.SharingFamily.Preservation (Incidence)
open DLDS.Compression.SharingFamily.Prefix (RootShape originalRoot root_level)
open DLDS.Flow.AuthorizedDependencyCoherence DLDS.Compression.SharingDependencyCoherence
namespace DLDS.Compression.Ancestry.AncestrySchedule

theorem next_coherent (k : Nat) (phase : Phase) (s : State) (u v : Vertex)
    (name : String) (z : State) (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (before : ProductionsCoherent s.productionList (Γ k)) (chosen : next phase s u v=some (name,z)) :
    ProductionsCoherent z.productionList (Γ k) := by
  cases phase with
  | mue =>
    simp only [next,DLDS.Compression.SharingFamily.next] at chosen
    split at chosen
    · split at chosen
      · cases chosen; exact DLDS.Compression.Ancestry.Uniform.deduction_coherent k s u v _ lev form before
      · contradiction
    · cases h : joint s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact DLDS.Compression.SharingFamily.joint_coherent k s u v out lev form before h
  | mde =>
    simp only [next,DLDS.Compression.SharingFamily.next] at chosen
    split at chosen
    · cases chosen; exact DLDS.Compression.SharingFamily.mdeState_coherent k s u v _ lev form before
    · cases h : mdeExtended s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact DLDS.Compression.SharingFamily.extended_coherent k s u v out lev form before h

theorem action_coherent (k : Nat) (phase : Phase) (s : State) (u v : Vertex)
    (a : DLDS.Compression.Adaptive.Action s) (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (before : ProductionsCoherent s.productionList (Γ k)) (chosen : action phase s u v=some a) :
    ProductionsCoherent a.next.productionList (Γ k) := by
  unfold action at chosen
  cases h : next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_coherent k phase s u v name z lev form before h
    · contradiction


theorem next_incidence (phase : Phase) (s : State) (u v : Vertex) (name : String) (z : State)
    (left : u∈s.graph.NODES) (different : u≠v) (form : u.FORMULA=v.FORMULA)
    (before : Incidence s) (chosen : next phase s u v=some (name,z)) : Incidence z := by
  cases phase with
  | mue =>
    simp only [next,DLDS.Compression.SharingFamily.next] at chosen
    split at chosen
    · rename_i p hp
      split at chosen
      · cases chosen; exact DLDS.Compression.Ancestry.Uniform.deduction_incidence s u v p left hp before
      · contradiction
    · cases h : joint s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact DLDS.Compression.SharingFamily.Preservation.joint_incidence s u v out left different form before h
  | mde =>
    simp only [next,DLDS.Compression.SharingFamily.next] at chosen
    split at chosen
    · rename_i tag d hp
      cases chosen; exact DLDS.Compression.SharingFamily.Preservation.prior_mde_incidence s u v tag d left different form before hp
    · cases h : mdeExtended s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact DLDS.Compression.SharingFamily.Preservation.extended_incidence s u v out left different form before h

theorem action_incidence (phase : Phase) (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (left : u∈s.graph.NODES) (different : u≠v) (form : u.FORMULA=v.FORMULA)
    (before : Incidence s) (chosen : action phase s u v=some a) : Incidence a.next := by
  unfold action at chosen
  cases h : next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_incidence phase s u v name z left different form before h
    · contradiction


theorem next_numbers (phase : Phase) (s : State) (u v : Vertex) (name : String) (z : State)
    (prior : (s.graph.NODES.map Vertex.NUMBER).Nodup) (chosen : next phase s u v=some (name,z)) :
    (z.graph.NODES.map Vertex.NUMBER).Nodup := by
  cases phase with
  | mue =>
    simp only [next,DLDS.Compression.SharingFamily.next] at chosen
    split at chosen
    · rename_i p hp
      split at chosen
      · cases chosen; exact DLDS.Compression.ContractionAlgebra.rewrite_numbers_nodup s.graph u v p prior
      · contradiction
    · cases h : joint s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact DLDS.Compression.SharingFamily.Preservation.joint_numbers s u v out prior h
  | mde =>
    simp only [next,DLDS.Compression.SharingFamily.next] at chosen
    split at chosen
    · rename_i tag d hp
      cases chosen; exact DLDS.Compression.SharingFamily.Preservation.prior_mde_numbers s u v tag d prior hp
    · cases h : mdeExtended s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact DLDS.Compression.SharingFamily.Preservation.extended_numbers s u v out prior h

theorem action_numbers (phase : Phase) (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (prior : (s.graph.NODES.map Vertex.NUMBER).Nodup) (chosen : action phase s u v=some a) :
    (a.next.graph.NODES.map Vertex.NUMBER).Nodup := by
  unfold action at chosen
  cases h : next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_numbers phase s u v name z prior h
    · contradiction


structure Frame (k : Nat) (s : State) : Prop where
  levels : _root_.DLDS.Flow.UnitLevels s.graph
  realized : Realized s.graph
  numbers : (s.graph.NODES.map Vertex.NUMBER).Nodup
  incidence : Incidence s
  shape : RootShape (originalRoot k) s.graph
  coherent : ProductionsCoherent s.productionList (Γ k)

theorem initial_frame (k : Nat) : Frame k (initial k) :=
  ⟨(DLDS.Compression.SharingFamily.Prefix.initial_geometry k).1,initial_realized k,
    DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt_node_numbers_nodup _ _ _,
    DLDS.Compression.SharingFamily.Preservation.initial_incidence k,DLDS.Compression.SharingFamily.Prefix.initial_shape k,
    DLDS.Compression.SharingDependencyCoherence.initial_coherent k⟩

theorem action_frame {k phase s u v rest} (prior : Frame k s)
    (head : pending phase s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action phase s u v=some a) : Frame k a.next := by
  have pair := pending_pair phase s.graph u v (by rw [head]; simp)
  have paths := action_paths phase s u v a pair.2.2.2.1 prior.levels prior.realized chosen
  exact ⟨paths.1,paths.2,action_numbers phase s u v a prior.numbers chosen,
    action_incidence phase s u v a pair.1 pair.2.2.1 pair.2.2.2.2 prior.incidence chosen,
    action_shape _ phase s u v a prior.shape (root_level k) pair.2.2.2.1 pair.1 chosen,
    action_coherent k phase s u v a pair.2.2.2.1 pair.2.2.2.2 prior.coherent chosen⟩

theorem trace_frame {k phase s z} (trace : Trace phase s z) (prior : Frame k s) : Frame k z := by
  induction trace with
  | refl => exact prior
  | step head chosen tail ih => exact ih (action_frame prior head _ chosen)


end DLDS.Compression.Ancestry.AncestrySchedule
