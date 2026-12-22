import DLDS.Compression.SharingFamily.Uniform.Coverage.SourceMaps
import DLDS.Compression.SharingFamily.Uniform.Frame

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.AuthorizedColourWalk
namespace DLDS.Compression.Ancestry.Uniform

theorem mue_pair_eligible (d : Graph) (u v : Vertex) (member : (u,v)∈pending .mue d) :
    ¬ (pureHyp d u=true ∧ pureHyp d v=true) := by
  simp only [pending,List.mem_mergeSort,List.mem_filter] at member
  rintro ⟨left,right⟩
  simp [left,right] at member

set_option maxHeartbeats 800000 in
theorem prior_mde_sources (s : State) (u v : Vertex) (tag : DLDS.Compression.MdeTranscription.Rule) (d : Graph)
    (covered : InputCovered s.graph) (sources : PureSources s.graph) (attached : DLDS.Compression.SimpleFusion.Attached s.graph)
    (ul : u∈s.graph.NODES) (vl : v∈s.graph.NODES) (same : u.FORMULA=v.FORMULA)
    (chosen : DLDS.Compression.MixedEliminationContraction.applyPair s.graph u v=some (tag,d)) :
    InputCovered (mdeState s u v d).graph ∧ PureSources (mdeState s u v d).graph := by
  unfold DLDS.Compression.MixedEliminationContraction.applyPair at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    constructor
    · exact (mde_collapse s u v _ _ same).input_covered covered
    · apply (mde_collapse s u v _ _ same).mde_sources sources attached ul vl
      · simp_all [pureHyp]
      · simp_all [pureHyp]
      · exact fun _=>⟨rfl,rfl⟩

set_option maxHeartbeats 800000 in
theorem extended_sources (s : State) (u v : Vertex) (z : State)
    (covered : InputCovered s.graph) (sources : PureSources s.graph) (attached : DLDS.Compression.SimpleFusion.Attached s.graph)
    (ul : u∈s.graph.NODES) (vl : v∈s.graph.NODES) (same : u.FORMULA=v.FORMULA)
    (chosen : mdeExtended s u v=some z) : InputCovered z.graph ∧ PureSources z.graph := by
  unfold mdeExtended at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    constructor
    · exact (mde_collapse s u v _ _ same).input_covered covered
    · apply (mde_collapse s u v _ _ same).mde_sources sources attached ul vl
      · simp_all
      · simp_all
      · exact fun _=>⟨rfl,rfl⟩

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem next_sources (phase : Phase) (s : State) (u v : Vertex) (name : String) (z : State)
    (covered : InputCovered s.graph) (sources : PureSources s.graph) (attached : DLDS.Compression.SimpleFusion.Attached s.graph)
    (member : (u,v)∈pending phase s.graph) (chosen : next phase s u v=some (name,z)) :
    InputCovered z.graph ∧ PureSources z.graph := by
  have pair := pending_pair phase s.graph u v member
  cases phase with
  | mue =>
    have eligible := mue_pair_eligible s.graph u v member
    simp only [next] at chosen
    split at chosen
    · rename_i p hp
      split at chosen
      · cases chosen
        have mapping := deduction_collapse s u v p hp
        exact ⟨mapping.input_covered covered,mapping.mue_sources covered sources attached pair.1 pair.2.1 eligible⟩
      · contradiction
    · cases h : joint s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        obtain ⟨change,mapping⟩ := joint_collapse s u v out pair.2.2.1 pair.2.2.2.2 h
        exact ⟨mapping.input_covered covered,mapping.mue_sources covered sources attached pair.1 pair.2.1 eligible⟩
  | mde =>
    simp only [next,DLDS.Compression.SharingFamily.next] at chosen
    split at chosen
    · rename_i tag d hp
      cases chosen
      exact prior_mde_sources s u v tag d covered sources attached pair.1 pair.2.1 pair.2.2.2.2 hp
    · cases h : mdeExtended s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact extended_sources s u v out covered sources attached pair.1 pair.2.1 pair.2.2.2.2 h

theorem action_sources {k phase s u v rest} (frame : Frame k s)
    (covered : InputCovered s.graph) (sources : PureSources s.graph)
    (head : pending phase s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action phase s u v=some a) : InputCovered a.next.graph ∧ PureSources a.next.graph := by
  unfold action at chosen
  cases h : next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen
      exact next_sources phase s u v name z covered sources frame.incidence.attached (by rw [head]; simp) h
    · contradiction

theorem trace_sources {k phase s z} (trace : Trace phase s z) (frame : Frame k s)
    (covered : InputCovered s.graph) (sources : PureSources s.graph) : InputCovered z.graph ∧ PureSources z.graph := by
  induction trace with
  | refl => exact ⟨covered,sources⟩
  | @step s z u v rest a head chosen tail ih =>
    have child := action_sources frame covered sources head a chosen
    exact ih (action_frame frame head a chosen) child.1 child.2

theorem initial_sources (k : Nat) : InputCovered (initial k).graph ∧ PureSources (initial k).graph :=
  ⟨input_covered_tree (DLDS.Size.SharingFamily.tree k) (DLDS.Size.SharingFamily.closed_formed k),
   pure_sources_tree (DLDS.Size.SharingFamily.tree k) (DLDS.Size.SharingFamily.closed_formed k)⟩


end DLDS.Compression.Ancestry.AncestrySchedule
