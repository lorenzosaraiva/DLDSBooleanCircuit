import DLDS.Compression.SharingFamily.Coherence
import DLDS.Compression.SharingFamily.FamilyStructure.WordGeometry
import DLDS.Flow.MixedDomain.Transport

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Flow
namespace DLDS.Compression.SharingFamily.Prefix
set_option maxHeartbeats 800000


theorem fan_boundary (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) :
    0<u.LEVEL ∧ p.priorUses=DLDS.Compression.MixedEliminationContraction.outgoing s.graph u ∧
      DLDS.Compression.MixedEliminationContraction.outgoing s.graph v=[p.freshUse] := by
  have positive : 0<u.LEVEL := by
    by_contra h
    simp [DLDS.Compression.Fan.plan,h,Bind.bind,Except.bind,MonadExceptOf.throw] at matched
  refine ⟨positive,?_⟩
  unfold DLDS.Compression.Fan.plan at matched
  repeat' first
    | contradiction
    | (replace matched := _root_.DLDS.Flow.Fusion.skipGuard _ _ _ _ matched)
    | (split at matched)
    | (dsimp at matched)
  all_goals cases matched; constructor <;> first | rfl | assumption

theorem fan_levels (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (same : u.LEVEL=v.LEVEL)
    (before : _root_.DLDS.Flow.UnitLevels s.graph) : _root_.DLDS.Flow.UnitLevels (DLDS.Compression.Fan.applyPlan s u v p).graph := by
  have bd := fan_boundary s u v p matched
  have right : p.freshUse∈s.graph.EDGES ∧ p.freshUse.START=v := by
    have h : p.freshUse∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph v := by rw [bd.2.2]; simp
    simpa only [DLDS.Compression.MixedEliminationContraction.outgoing,List.mem_filter,beq_iff_eq] using h
  have rightLevel := before p.freshUse right.1
  rw [right.2] at rightLevel
  intro e he
  simp only [DLDS.Compression.Fan.applyPlan,DLDS.Compression.Fan.graph,List.mem_eraseDups,List.mem_map,List.mem_append,DLDS.Compression.Fan.outgoing] at he
  obtain ⟨prior,ho,rfl⟩ := he
  apply DLDS.Compression.ContractionAlgebra.mapped_edge_levels u v prior same
  rcases ho with kept | use
  · exact before prior (List.mem_filter.mp kept).1
  · rcases use with left | fresh
    · rw [bd.2.1] at left
      exact before prior (List.mem_filter.mp left).1
    · split at fresh
      · have eq : prior=edge v p.freshUse.END p.channel p.label := by simpa using fresh
        subst prior
        exact rightLevel
      · contradiction

theorem joint_geometry (s : State) (u v : Vertex) (z : State)
    (same : u.LEVEL=v.LEVEL) (levels : _root_.DLDS.Flow.UnitLevels s.graph)
    (chosen : joint s u v=some z) : _root_.DLDS.Flow.UnitLevels z.graph ∧ WordFit z.graph := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error message => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals
      cases chosen
      exact ⟨DLDS.Compression.JointRecolour.levels _ _ (fan_levels s u v p hp same levels),
        DLDS.Compression.JointRecolour.word_fit _ _ (fan_levels s u v p hp same levels)⟩

theorem prior_mde_geometry (s : State) (u v : Vertex) (tag : DLDS.Compression.MdeTranscription.Rule) (d : Graph)
    (same : u.LEVEL=v.LEVEL) (levels : _root_.DLDS.Flow.UnitLevels s.graph) (fit : WordFit s.graph)
    (chosen : DLDS.Compression.MixedEliminationContraction.applyPair s.graph u v=some (tag,d)) :
    _root_.DLDS.Flow.UnitLevels (mdeState s u v d).graph ∧ WordFit (mdeState s u v d).graph := by
  unfold DLDS.Compression.MixedEliminationContraction.applyPair at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    constructor
    · exact mde_levels s.graph u v (edge u v 0 []) (edge u v 0 []) same levels
    · apply mde_fit s u v _ _ same fit
      all_goals simp_all [DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge]

theorem extended_geometry (s : State) (u v : Vertex) (z : State)
    (same : u.LEVEL=v.LEVEL) (levels : _root_.DLDS.Flow.UnitLevels s.graph) (fit : WordFit s.graph)
    (chosen : mdeExtended s u v=some z) : _root_.DLDS.Flow.UnitLevels z.graph ∧ WordFit z.graph := by
  unfold mdeExtended at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    constructor
    · exact mde_levels s.graph u v (edge u v 0 []) (edge u v 0 []) same levels
    · apply mde_fit s u v _ _ same fit
      all_goals simp_all [DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge]

theorem next_geometry (phase : Phase) (s : State) (u v : Vertex) (name : String) (z : State)
    (same : u.LEVEL=v.LEVEL) (levels : _root_.DLDS.Flow.UnitLevels s.graph) (fit : WordFit s.graph)
    (chosen : next phase s u v=some (name,z)) : _root_.DLDS.Flow.UnitLevels z.graph ∧ WordFit z.graph := by
  cases phase with
  | mue =>
    simp only [next] at chosen
    split at chosen
    · rename_i p hp
      split at chosen
      · cases chosen
        exact ⟨DLDS.Compression.ContractionAlgebra.rewrite_levels _ _ _ _ (DLDS.Flow.Fusion.matched_boundary _ _ _ _ hp) levels,
          deduction_fit _ _ _ _ levels fit same (DLDS.Flow.Fusion.matched_pair _ _ _ _ hp).2.2.1⟩
      · contradiction
    · cases h : joint s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact joint_geometry s u v out same levels h
  | mde =>
    simp only [next] at chosen
    split at chosen
    · rename_i tag d hp
      cases chosen
      exact prior_mde_geometry s u v tag d same levels fit hp
    · cases h : mdeExtended s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact extended_geometry s u v out same levels fit h

end DLDS.Compression.SharingFamily.Prefix
