import DLDS.Compression.SharingFamily.FamilyStructure.TransitionGeometry

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Flow
namespace DLDS.Compression.SharingFamily.Prefix

inductive InPhase (test : State → Bool) (phase : Phase) : State → State → Prop
  | refl (s) : InPhase test phase s s
  | step {s z : State} {u v rest} {a : DLDS.Compression.Adaptive.Action s}
      (parent : test s=true) (head : pending phase s.graph=(u,v)::rest)
      (chosen : action phase s u v=some a)
      (tail : InPhase test phase a.next z) : InPhase test phase s z

theorem inPhase_trace {test phase s z} (h : InPhase test phase s z) : Trace phase s z := by
  induction h with
  | refl => exact .refl _
  | step _ head chosen _ ih => exact .step head chosen ih


inductive Reached (k : Nat) : Phase → State → Prop
  | mue {s} (pref : InPhase sharedGate .mue (initial k) s) : Reached k .mue s
  | mde {middle s}
      (first : InPhase sharedGate .mue (initial k) middle)
      (endPhase : pending .mue middle.graph=[]) (passed : sharedGate middle=true)
      (second : InPhase sharedGate .mde middle s) : Reached k .mde s


theorem action_geometry (phase : Phase) (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (same : u.LEVEL=v.LEVEL) (levels : _root_.DLDS.Flow.UnitLevels s.graph) (fit : WordFit s.graph)
    (chosen : action phase s u v=some a) : _root_.DLDS.Flow.UnitLevels a.next.graph ∧ WordFit a.next.graph := by
  unfold action at chosen
  cases h : next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_geometry phase s u v name z same levels fit h
    · contradiction

theorem trace_geometry {phase s z} (h : Trace phase s z)
    (levels : _root_.DLDS.Flow.UnitLevels s.graph) (fit : WordFit s.graph) :
    _root_.DLDS.Flow.UnitLevels z.graph ∧ WordFit z.graph := by
  induction h with
  | refl => exact ⟨levels,fit⟩
  | @step s z u v rest a head chosen tail ih =>
    have pair := pending_pair phase s.graph u v (by rw [head]; simp)
    have after := action_geometry phase s u v a pair.2.2.2.1 levels fit chosen
    exact ih after.1 after.2

theorem initial_geometry (k : Nat) : _root_.DLDS.Flow.UnitLevels (initial k).graph ∧ WordFit (initial k).graph :=
  ⟨DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt_edges_leveled _ _ _,by intro a h; cases h⟩

theorem reached_geometry {k phase s} (h : Reached k phase s) :
    _root_.DLDS.Flow.UnitLevels s.graph ∧ WordFit s.graph := by
  have init := initial_geometry k
  cases h with
  | mue pref => exact trace_geometry (inPhase_trace pref) init.1 init.2
  | mde first _ _ second =>
    have mid := trace_geometry (inPhase_trace first) init.1 init.2
    exact trace_geometry (inPhase_trace second) mid.1 mid.2


end DLDS.Compression.SharingFamily.Prefix

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion
namespace DLDS.Compression.SharingFamily.Prefix


theorem first_least (phase : Phase) (d : Graph) (p : Vertex × Vertex) (rest)
    (head : pending phase d=p::rest) (q : Vertex × Vertex) (member : q∈pending phase d) :
    p.1.LEVEL≤q.1.LEVEL := by
  have sorted : (pending phase d).Pairwise (fun a b=>a.1.LEVEL≤b.1.LEVEL) := by
    unfold pending
    have h := List.pairwise_mergeSort
      (le := fun a b : Vertex × Vertex => decide (a.1.LEVEL≤b.1.LEVEL))
      (by intro a b c ab bc; simp only [decide_eq_true_eq] at *; omega)
      (by intro a b; simp only [Bool.or_eq_true,decide_eq_true_eq]; omega)
      ((DLDS.Compression.Adaptive.pairs d.NODES).filter fun p=>phase == .mde || !(pureHyp d p.1 && pureHyp d p.2))
    simpa only [decide_eq_true_eq] using h
  rw [head] at member sorted
  rcases List.mem_cons.mp member with rfl | member
  · omega
  · exact (List.pairwise_cons.mp sorted).1 q member


end DLDS.Compression.SharingFamily.Prefix

end
