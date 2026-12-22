import DLDS.Compression.ContractionScan.Scheduler
 

namespace DLDS.Compression.Admission
open DLDS.Flow Fusion SharingFamily HorizontalCompressionInput

private def trialView {s : State} (x : Except (Reason × String) (Adaptive.Action s)) : Except (Reason × String) (String × Graph) :=
  x.map (fun a => (a.name,a.next.graph))

private theorem trial_deduction (goal : Formula) (phase : Phase) (g : Graph) (a b : _root_.DLDS.Flow.ProductionList) (u v : Vertex) :
    trialView (trial goal phase ⟨g,a⟩ u v) = trialView (trial goal phase ⟨g,b⟩ u v) := by
  have eq := next_graph_independent phase g a b u v
  unfold trial
  cases ha : EmptyRoute.action phase ⟨g,a⟩ u v with
  | none =>
    cases hb : EmptyRoute.action phase ⟨g,b⟩ u v with
    | none => rfl
    | some => simp_all
  | some x =>
    cases hb : EmptyRoute.action phase ⟨g,b⟩ u v with
    | none => simp_all
    | some y =>
      simp only [ha,hb,Option.map_some,Option.some.injEq,Prod.mk.injEq] at eq
      obtain ⟨name,graph⟩ := eq
      change trialView (if validB x.next.graph then (if DLDS.hasGoal goal x.next.graph then .ok x else .error (.goalFailed,x.name)) else .error (.gateFailed,x.name)) = _
      change _ = trialView (if validB y.next.graph then (if DLDS.hasGoal goal y.next.graph then .ok y else .error (.goalFailed,y.name)) else .error (.gateFailed,y.name))
      rw [graph,name]
      split <;> first | rfl | (split <;> simp [trialView,Except.map,name,graph])

/-- The ordinary graph-tested trial has the same outcome after projecting away the table. -/
theorem ordinary_trial_independent (goal : Formula) (phase : Phase) (g : Graph)
    (a b : _root_.DLDS.Flow.ProductionList) (u v : Vertex) :
    (trial goal phase ⟨g,a⟩ u v).map (fun x => (x.name,x.next.graph)) =
    (trial goal phase ⟨g,b⟩ u v).map (fun x => (x.name,x.next.graph)) :=
  trial_deduction goal phase g a b u v


end DLDS.Compression.Admission
