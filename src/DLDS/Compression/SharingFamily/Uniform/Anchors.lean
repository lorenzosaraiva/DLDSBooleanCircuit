import DLDS.Compression.Ancestry.Driver
import DLDS.Compression.Ancestry.Fan
import DLDS.Compression.Ancestry.MDE

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.AuthorizedColourWalk
namespace DLDS.Compression.Ancestry.Uniform

def Anchored (d : Graph) : Prop :=
  ∀ a∈d.PATHS, ∃ e∈d.EDGES, e.END=a.START

theorem anchor_map {d target f change x} (mapping : EdgeMap d target f change)
    (anchor : ∃ e∈d.EDGES,e.END=x) : ∃ e∈target.EDGES,e.END=f x := by
  obtain ⟨e,he,endEq⟩ := anchor
  exact ⟨change e,mapping.member e he,by rw [mapping.finish,endEq]⟩

theorem carry_anchor {d target f change a} (mapping : EdgeMap d target f change)
    (anchor : ∃ e∈d.EDGES,e.END=a.START) (b : Ancestral)
    (member : b∈carry d change f a) : ∃ e∈target.EDGES,e.END=b.START := by
  obtain ⟨w,_,rfl⟩ := List.mem_map.mp member
  exact anchor_map mapping anchor

theorem side_anchor {d target f change} (mapping : EdgeMap d target f change)
    (before : Anchored d) (x : Vertex) (kind : DLDS.Compression.Contraction.Kind)
    (b : Ancestral) (member : b∈side d f change x kind) :
    ∃ e∈target.EDGES,e.END=b.START := by
  simp only [side] at member
  split at member
  · contradiction
  · split at member
    · obtain ⟨a,ha,hb⟩ := List.mem_flatMap.mp member
      exact carry_anchor mapping (before a (List.mem_filter.mp ha).1) b hb
    · split at member
      · simp only [List.mem_flatMap,List.mem_map] at member
        obtain ⟨e,_,out,ho,rfl⟩ := member
        exact anchor_map mapping ⟨out,(List.mem_filter.mp ho).1,rfl⟩
      · simp only [List.mem_flatMap,List.mem_map] at member
        obtain ⟨a,ha,e,_,w,_,rfl⟩ := member
        exact anchor_map mapping (before a (List.mem_filter.mp ha).1)

theorem deduction_anchored (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (before : Anchored s.graph) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) :
    Anchored (deduction s u v p).graph := by
  have mapping := deduction_mapping s.graph u v p matched
  intro b hb
  simp only [deduction,deductionGraph,List.mem_eraseDups,records,List.mem_append] at hb
  rcases hb with (kept|left)|right
  · obtain ⟨a,ha,hb⟩ := List.mem_flatMap.mp kept
    exact carry_anchor mapping (before a (List.mem_filter.mp ha).1) b hb
  · exact side_anchor mapping before u p.leftKind b left
  · exact side_anchor mapping before v p.rightKind b right

theorem fan_anchored (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (before : Anchored s.graph) (matched : DLDS.Compression.Fan.plan s u v=.ok p) :
    Anchored (DLDS.Compression.Fan.applyPlan s u v p).graph := by
  have frame := DLDS.Compression.Fan.plan_presentation s u v p matched
  have mapping := fan_mapping s u v p frame
  have fresh : p.freshUse∈s.graph.EDGES := by
    have member : p.freshUse∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph v := by rw [frame.fresh]; simp
    exact ((DLDS.Compression.Fan.outgoing_member _ _ _).mp member).1
  intro b hb
  simp only [DLDS.Compression.Fan.applyPlan,DLDS.Compression.Fan.graph,List.mem_eraseDups,List.mem_map,DLDS.Compression.Fan.records,List.mem_append] at hb
  obtain ⟨a,(kept|moved)|updated,rfl⟩ := hb
  · exact anchor_map mapping (before a (List.mem_filter.mp kept).1)
  · obtain ⟨prior,ho,rfl⟩ := moved
    exact anchor_map mapping (before prior (List.mem_filter.mp ho).1)
  · cases List.mem_singleton.mp updated
    exact anchor_map mapping ⟨p.freshUse,fresh,rfl⟩

theorem recolour_anchored (s : State) (selected : Deduction) (before : Anchored s.graph) :
    Anchored (DLDS.Compression.JointRecolour.apply s selected).graph := by
  intro a ha
  simp only [DLDS.Compression.JointRecolour.apply,DLDS.Compression.JointRecolour.graph,List.mem_eraseDups,
    DLDS.Compression.JointRecolour.records,List.mem_flatMap,List.mem_map] at ha
  obtain ⟨prior,ho,w,_,rfl⟩ := ha
  obtain ⟨e,he,endEq⟩ := before prior ho
  refine ⟨DLDS.Compression.JointRecolour.edgeMap selected e,?_,?_⟩
  · simp only [DLDS.Compression.JointRecolour.apply,DLDS.Compression.JointRecolour.graph,List.mem_eraseDups,List.mem_map]
    exact ⟨e,he,rfl⟩
  · simpa using endEq

theorem joint_anchored (s : State) (u v : Vertex) (z : State)
    (before : Anchored s.graph) (chosen : joint s u v=some z) : Anchored z.graph := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error message => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact recolour_anchored _ _ (fan_anchored s u v p before hp)

theorem pure_no_anchor {d : Graph} {x : Vertex} (pure : pureHyp d x=true)
    {a : Ancestral} (anchor : ∃ e∈d.EDGES,e.END=a.START) : a.START≠x := by
  intro eq
  obtain ⟨e,he,endEq⟩ := anchor
  have empty : DLDS.Compression.MixedEliminationContraction.incoming d x=[] := by simpa using (DLDS.Compression.SharingFamily.Preservation.and_true.mp pure).2
  have member : e∈DLDS.Compression.MixedEliminationContraction.incoming d x := by
    simp only [DLDS.Compression.MixedEliminationContraction.incoming,List.mem_filter]
    exact ⟨he,by simpa [endEq,eq]⟩
  simpa [empty] using member

theorem mde_anchored (s : State) (u v : Vertex) (l r : Deduction)
    (before : Anchored s.graph) (left : pureHyp s.graph u=true) (right : pureHyp s.graph v=true) :
    Anchored (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph := by
  have mapping := mde_mapping s u v l r
  intro a ha
  simp only [mdeState,List.mem_eraseDups,List.mem_append,List.mem_map,DLDS.Compression.MixedEliminationContraction.rewrite] at ha
  rcases ha with ⟨prior,ho,rfl⟩ | ⟨prior,ho,rfl⟩
  · have anchor := before prior ho
    have fixed := _root_.DLDS.Compression.Ancestry.Uniform.mde_fixed u v prior.START (pure_no_anchor left anchor) (pure_no_anchor right anchor)
    have result := anchor_map mapping anchor
    unfold DLDS.Compression.MixedEliminationContraction.rewriteAncestor
    split <;> first | simpa only [fixed] using result | skip
    split <;> simpa only [fixed] using result
  · exact anchor_map mapping (before prior ho)

set_option maxHeartbeats 800000 in
theorem prior_mde_anchored (s : State) (u v : Vertex) (tag : DLDS.Compression.MdeTranscription.Rule) (d : Graph)
    (before : Anchored s.graph) (chosen : DLDS.Compression.MixedEliminationContraction.applyPair s.graph u v=some (tag,d)) :
    Anchored (mdeState s u v d).graph := by
  unfold DLDS.Compression.MixedEliminationContraction.applyPair at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    apply mde_anchored s u v _ _ before <;> simp_all [pureHyp]

set_option maxHeartbeats 800000 in
theorem extended_mde_anchored (s : State) (u v : Vertex) (z : State)
    (before : Anchored s.graph) (chosen : mdeExtended s u v=some z) : Anchored z.graph := by
  unfold mdeExtended at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    apply mde_anchored s u v _ _ before <;> simp_all [pureHyp]

end DLDS.Compression.Ancestry.Uniform

namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem next_anchored (phase : Phase) (s : State) (u v : Vertex) (name : String) (z : State)
    (before : Anchored s.graph) (chosen : next phase s u v=some (name,z)) : Anchored z.graph := by
  cases phase with
  | mue =>
    simp only [next] at chosen
    split at chosen
    · rename_i p hp
      split at chosen
      · cases chosen; exact deduction_anchored s u v p before hp
      · contradiction
    · cases h : joint s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact joint_anchored s u v out before h
  | mde =>
    simp only [next,DLDS.Compression.SharingFamily.next] at chosen
    split at chosen
    · rename_i tag d hp
      cases chosen; exact prior_mde_anchored s u v tag d before hp
    · cases h : mdeExtended s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact extended_mde_anchored s u v out before h

theorem action_anchored (phase : Phase) (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (before : Anchored s.graph) (chosen : action phase s u v=some a) : Anchored a.next.graph := by
  unfold action at chosen
  cases h : next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_anchored phase s u v name z before h
    · contradiction

theorem trace_anchored {phase s z} (trace : Trace phase s z) (before : Anchored s.graph) : Anchored z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih =>
    exact ih (action_anchored phase s u v a before chosen)

theorem initial_anchored (k : Nat) : Anchored (initial k).graph := by
  intro a ha
  change a∈(DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph (DLDS.Size.SharingFamily.tree k)).PATHS at ha
  rw [DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph_paths] at ha
  contradiction


end DLDS.Compression.Ancestry.AncestrySchedule
