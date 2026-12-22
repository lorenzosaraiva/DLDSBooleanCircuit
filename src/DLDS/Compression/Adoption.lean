import DLDS.Compression.Admission
 

namespace DLDS.Compression.Admission
open DLDS.Flow Fusion SharingFamily

private abbrev view {s : State} (a : Adaptive.Action s) : String × Graph := (a.name,a.next.graph)

private theorem joint_deduction (g : Graph) (a b : _root_.DLDS.Flow.ProductionList) (u v : Vertex) :
    (SharingFamily.joint ⟨g,a⟩ u v).map State.graph = (SharingFamily.joint ⟨g,b⟩ u v).map State.graph := by
  unfold SharingFamily.joint
  change (Option.map _ ((Fan.plan ⟨g,a⟩ u v).toOption >>= _)) =
    (Option.map _ ((Fan.plan ⟨g,a⟩ u v).toOption >>= _))
  cases (Fan.plan ⟨g,a⟩ u v).toOption with
  | none => rfl
  | some p =>
    simp only [bind,Option.bind]
    cases p.common <;> dsimp only [Fan.applyPlan]
    all_goals first | rfl | (split <;> first | rfl | (split <;> rfl))

private theorem extended_deduction (g : Graph) (a b : _root_.DLDS.Flow.ProductionList) (u v : Vertex) :
    (mdeExtended ⟨g,a⟩ u v).map State.graph = (mdeExtended ⟨g,b⟩ u v).map State.graph := by
  unfold mdeExtended
  dsimp only
  repeat' first | rfl | split

private theorem next_view (phase : Phase) (g : Graph) (a b : _root_.DLDS.Flow.ProductionList) (u v : Vertex) :
    (Ancestry.AncestrySchedule.next phase ⟨g,a⟩ u v).map (fun p => (p.1,p.2.graph)) =
    (Ancestry.AncestrySchedule.next phase ⟨g,b⟩ u v).map (fun p => (p.1,p.2.graph)) := by
  cases phase with
  | mue =>
    simp only [Ancestry.AncestrySchedule.next]
    cases Contraction.plan g u v with
    | ok p => dsimp only <;> split <;> rfl
    | error msg =>
      exact congrArg (Option.map (fun g => ("joint-common-lambda",g))) (joint_deduction g a b u v) |> fun h => by
        simpa only [Option.map_map,Function.comp_def] using h
  | mde =>
    unfold Ancestry.AncestrySchedule.next SharingFamily.next
    cases MixedEliminationContraction.applyPair g u v with
    | some p => cases p; rfl
    | none =>
      have h := congrArg (Option.map (fun g => ("MDE-exhausted-or-fan+retained-addresses",g))) (extended_deduction g a b u v)
      simpa only [Option.map_map,Function.comp_def] using h

private theorem ancestry_view (phase : Phase) (g : Graph) (a b : _root_.DLDS.Flow.ProductionList) (u v : Vertex) :
    (Ancestry.AncestrySchedule.action phase ⟨g,a⟩ u v).map view =
    (Ancestry.AncestrySchedule.action phase ⟨g,b⟩ u v).map view := by
  have eq := next_view phase g a b u v
  unfold Ancestry.AncestrySchedule.action
  cases ha : Ancestry.AncestrySchedule.next phase ⟨g,a⟩ u v with
  | none => cases hb : Ancestry.AncestrySchedule.next phase ⟨g,b⟩ u v <;> simp_all
  | some pa =>
    obtain ⟨na,ga,ta⟩ := pa
    cases hb : Ancestry.AncestrySchedule.next phase ⟨g,b⟩ u v with
    | none => simp_all
    | some pb =>
      obtain ⟨nb,gb,tb⟩ := pb
      simp only [ha,hb,Option.map_some,Option.some.injEq,Prod.mk.injEq] at eq
      obtain ⟨rfl,rfl⟩ := eq
      dsimp only [bind,Option.bind]
      split <;> rfl

private theorem guarded_view (phase : Phase) (g : Graph) (a b : _root_.DLDS.Flow.ProductionList) (u v : Vertex) :
    (GuardedContraction.action phase ⟨g,a⟩ u v).map view =
    (GuardedContraction.action phase ⟨g,b⟩ u v).map view := by
  cases phase with
  | mde => exact ancestry_view .mde g a b u v
  | mue =>
    simp only [GuardedContraction.action]
    cases hp : Contraction.plan g u v with
    | error => exact ancestry_view .mue g a b u v
    | ok p =>
      dsimp only [Ancestry.deduction]
      split
      · exact ancestry_view .mue g a b u v
      · split <;> rfl

theorem next_graph_independent (phase : Phase) (g : Graph) (a b : _root_.DLDS.Flow.ProductionList) (u v : Vertex) :
    (EmptyRoute.action phase ⟨g,a⟩ u v).map (fun act => (act.name,act.next.graph)) =
    (EmptyRoute.action phase ⟨g,b⟩ u v).map (fun act => (act.name,act.next.graph)) := by
  have eq := guarded_view phase g a b u v
  unfold EmptyRoute.action
  cases ha : GuardedContraction.action phase ⟨g,a⟩ u v <;>
    cases hb : GuardedContraction.action phase ⟨g,b⟩ u v
  · cases phase with
    | mde => rfl
    | mue => cases EmptyRoute.plan g u v with
             | error => rfl
             | ok p => dsimp only [Ancestry.deduction]; split <;> rfl
  · simp_all
  · simp_all
  · simpa only [ha,hb] using eq

end DLDS.Compression.Admission
