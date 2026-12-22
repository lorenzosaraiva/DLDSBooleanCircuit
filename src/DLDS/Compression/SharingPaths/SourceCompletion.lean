import DLDS.Compression.SharingFamily.CombinedRoutesComplete
import DLDS.Compression.SharingPaths.PeerTrace

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.Ancestry DLDS.Compression.Ancestry.Uniform
namespace DLDS.Size.SharingPaths

theorem mde_peers_ports {k s u v} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s)
    (hu : u∈s.graph.NODES) (same : u.FORMULA=v.FORMULA)
    (pureU : pureHyp s.graph u=true) (pureV : pureHyp s.graph v=true)
    (sources : PureSources s.graph) (before : IncomingPeers s.graph)
    (ports : FreshPorts s.graph) (l r : Deduction) :
    IncomingPeers (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph ∧
    FreshPorts (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph := by
  have rep : DLDS.Compression.MixedEliminationContraction.replacement u v=DLDS.Compression.Contraction.replacement u v := by
    simp [DLDS.Compression.MixedEliminationContraction.replacement,DLDS.Compression.Contraction.replacement,(pure_empty pureU).1]
  have loc : mdeLoc u v=location u v := by
    funext x
    simp [mdeLoc,location,DLDS.Compression.MixedEliminationContraction.replaceEndpoint,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,rep]
  have mapping : CollapseMap s.graph (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph
      u v (DLDS.Compression.Contraction.replacement u v) (location u v)
      (DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.MixedEliminationContraction.replacement u v)) := by
    simpa only [rep,loc] using mde_collapse s u v l r same
  refine ⟨?_,mapping.fresh_ports ports⟩
  apply incoming_peers_collapse mapping frame.incidence.attached frame.numbers hu before
  · intro e he selected
    rcases selected with left | right
    · exact False.elim (pure_no_incoming pureU e he left)
    · exact False.elim (pure_no_incoming pureV e he right)
  · intro e he flag colour
    exact colour
  · intro e he f hf ends ne selected other
    change e.COLOUR=0
    rcases selected with left | right
    · exact (sources u hu pureU).1 e he left |>.1
    · exact (sources v (right ▸ (frame.incidence.attached e he).1) pureV).1 e he right |>.1

theorem mde_next_peers_ports {k s u v name z} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s)
    (member : (u,v)∈pending .mde s.graph) (finished : pending .mue s.graph=[])
    (sources : PureSources s.graph) (before : IncomingPeers s.graph)
    (ports : FreshPorts s.graph) (chosen : DLDS.Compression.Ancestry.AncestrySchedule.next .mde s u v=some (name,z)) :
    IncomingPeers z.graph ∧ FreshPorts z.graph := by
  have pair := pending_pair .mde s.graph u v member
  have pure := mde_pair_pure s.graph u v finished member
  simp only [DLDS.Compression.Ancestry.AncestrySchedule.next,DLDS.Compression.SharingFamily.next] at chosen
  split at chosen
  · rename_i tag d hp
    cases chosen
    unfold DLDS.Compression.MixedEliminationContraction.applyPair at hp
    repeat' first | contradiction | split at hp | dsimp at hp
    all_goals cases hp; exact mde_peers_ports frame pair.1 pair.2.2.2.2 pure.1 pure.2 sources before ports _ _
  · cases h : mdeExtended s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      unfold mdeExtended at h
      repeat' first | contradiction | split at h | dsimp at h
      all_goals cases h; exact mde_peers_ports frame pair.1 pair.2.2.2.2 pure.1 pure.2 sources before ports _ _

theorem mde_action_peers_ports {k s u v rest} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s)
    (head : pending .mde s.graph=(u,v)::rest) (finished : pending .mue s.graph=[])
    (sources : PureSources s.graph) (before : IncomingPeers s.graph)
    (ports : FreshPorts s.graph) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action .mde s u v=some a) :
    IncomingPeers a.next.graph ∧ FreshPorts a.next.graph := by
  unfold DLDS.Compression.Ancestry.AncestrySchedule.action at chosen
  cases h : DLDS.Compression.Ancestry.AncestrySchedule.next .mde s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen
      exact mde_next_peers_ports frame (by rw [head]; simp) finished sources before ports h
    · contradiction

theorem mde_trace_peers_ports {k s z} (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mde s z)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (finished : pending .mue s.graph=[])
    (covered : InputCovered s.graph) (sources : PureSources s.graph)
    (before : IncomingPeers s.graph) (ports : FreshPorts s.graph) :
    IncomingPeers z.graph ∧ FreshPorts z.graph := by
  induction trace with
  | refl => exact ⟨before,ports⟩
  | @step s z u v rest a head chosen tail ih =>
    have child := mde_action_peers_ports frame head finished sources before ports a chosen
    have src := DLDS.Compression.Ancestry.AncestrySchedule.action_sources frame covered sources head a chosen
    exact ih (DLDS.Compression.Ancestry.AncestrySchedule.action_frame frame head a chosen) (DLDS.Compression.Ancestry.AncestrySchedule.action_mde_normal frame head finished a chosen)
      src.1 src.2 child.1 child.2

theorem completed_peers_ports (k : Nat) :
    IncomingPeers (DLDS.Compression.Output.execute k).state.graph ∧
    FreshPorts (DLDS.Compression.Output.execute k).state.graph := by
  have first := DLDS.Compression.Ancestry.AncestrySchedule.mue_output k
  have frame := DLDS.Compression.Ancestry.AncestrySchedule.trace_frame first.1 (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k)
  have src := DLDS.Compression.Ancestry.AncestrySchedule.trace_sources first.1 (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k) (DLDS.Compression.Ancestry.AncestrySchedule.initial_sources k).1 (DLDS.Compression.Ancestry.AncestrySchedule.initial_sources k).2
  exact mde_trace_peers_ports (DLDS.Compression.Output.execute_phases k).1 frame first.2.1
    src.1 src.2 (mue_completed_peers k) (DLDS.Compression.Ancestry.AncestrySchedule.mue_trace_ports first.1 (DLDS.Compression.Ancestry.AncestrySchedule.initial_ports k))

theorem completed_walk_nonzero_count (k : Nat)
    {x z : Vertex} {word : ColourPath}
    (walk : DLDS.Flow.AuthorizedColourWalk.Walk (DLDS.Compression.Output.execute k).state.graph x word z) :
    (word.filter (· != 0)).length ≤ 1 := by
  have frame := DLDS.Compression.Output.execute_frame k
  have properties := completed_peers_ports k
  exact walk_nonzero_count
    (zero_incoming_of_complete _ frame.levels frame.incidence.attached
      (DLDS.Compression.Output.execute_phases k).2.1 properties.1)
    (fresh_zero_of_ports _ frame.incidence.attached properties.2) walk

theorem completed_path_nonzero_count (k : Nat) (a : Ancestral)
    (member : a∈(DLDS.Compression.Output.execute k).state.graph.PATHS) :
    (a.COLOURS.filter (· != 0)).length ≤ 1 :=
  completed_walk_nonzero_count k ((DLDS.Compression.Output.execute_frame k).realized a member)

end DLDS.Size.SharingPaths
