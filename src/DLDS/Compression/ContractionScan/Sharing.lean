import DLDS.Compression.ContractionScan.Driver
import DLDS.Compression.SharingPaths.StrictCertificate
 

namespace DLDS.Compression.ContractionScan
open DLDS.Flow Routes ProductionRows Fusion SharingFamily SharingFamily.Prefix
open DLDS.Compression.SharingDependencyCoherence DLDS.Flow.AuthorizedDependencyCoherence
open DLDS.Size.SharingFamily
open Ancestry.AncestrySchedule

open private coherent_routes from DLDS.Compression.SharingPaths.StrictCertificate

private theorem frame_valid {k s} (frame : Frame k s)
    (inc : FormulaIncidence (SharingFamily.initial k).graph s.graph) (gate : Output.gate s=true) :
    Valid s.graph := by
  have old := (Output.valid_iff_live frame).mpr ((Output.gate_iff_live frame).mp gate)
  refine (valid_iff_full_roots_closed old).mpr ?_
  intro x hx terminal r present
  obtain rfl := frame.terminal x hx (List.isEmpty_iff.mp terminal)
  have ctx := evaluate_dependencies (enabled_of_productionList (full_coherent_of_incidence k _ inc frame.levels)) _ _ _ present
  have words : WordFrame (productions s.graph) := fun _ _ entry seed member =>
    selected_seed_fit (Ancestry.realized_fit frame.levels frame.realized)
      ⟨entry,productions_authorized _ _ _ entry⟩ seed member
  exact ⟨ctx.trans (Fan.zero_assignment k _ (root_level k)),
    level_zero_exhausts _ _ frame.levels words _ (root_level k) _ _ present⟩

private theorem first_incidence (k : Nat) :
    FormulaIncidence (SharingFamily.initial k).graph (SharingFamily.initial k).graph :=
  ⟨fun x hx h => ⟨x,hx,h,rfl⟩,fun e he => ⟨e,he,rfl,rfl⟩⟩

private theorem ordinary_accepted {goal phase s u v} {a : Adaptive.Action s}
    (chosen : EmptyRoute.action phase s u v=some a) (ok : Valid a.next.graph)
    (root : goalCheck goal a.next=true) : trial goal phase s u v=.ok a := by
  have test : validB (Output.exportState a.next).graph=true := (validB_iff _).mpr ok
  simp only [trial,Admission.trial,chosen,Admission.checkAction,test,root,ite_true,Except.tryCatch]

private theorem follow_trace {phase start z} (step : Step)
    (accept : ∀ {s u v rest} {a : Adaptive.Action s}, Ancestry.AncestrySchedule.Trace phase start s →
      pending phase s.graph=(u,v)::rest → Ancestry.AncestrySchedule.action phase s u v=some a → step s u v=.ok a)
    (finished : pending phase z.graph=[]) (s : State)
    (path : Ancestry.AncestrySchedule.Trace phase s z) (past : Ancestry.AncestrySchedule.Trace phase start s) :
    (DistinctUses.scanWith phase step s [] (pending phase s.graph)).state=z := by
  induction path with
  | refl => rw [finished,DistinctUses.scanWith]
  | @step parent child u v rest a head chosen tail ih =>
    have success := accept past head chosen
    rw [head,DistinctUses.scanWith]
    simpa only [skippedB,key,List.map_nil,List.contains_nil,Bool.false_eq_true,if_false,success] using
      ih finished (past.transitive (.step head chosen (.refl _)))

theorem _root_.DLDS.Size.SharingFamily.compressPairwise_output (k : Nat) : compressPairwise (DLDS.Size.SharingFamily.tree k)=(Output.execute k).state.graph := by
  let base := SharingFamily.initial k
  let mid := (Ancestry.AncestrySchedule.runPhase .mue base).state
  let goal := (DLDS.Size.SharingFamily.tree k).conclusion
  let stage := fun ph (s : State) => DistinctUses.scanWith ph (trial goal ph) s [] (pending ph s.graph)
  have firstPath := (Ancestry.AncestrySchedule.mue_output k).1
  have first : (stage .mue base).state=mid := by
    apply follow_trace _ _ (Ancestry.AncestrySchedule.mue_output k).2.1 base firstPath (.refl _)
    intro s u v rest a past head action
    have next := past.transitive (.step head action (.refl _))
    have frame := trace_frame next (initial_frame k)
    have gate := Output.seedFirst_gate frame (mue_every_prefix_ready next)
    apply ordinary_accepted _ (frame_valid frame (trace_formula_incidence (first_incidence k) next) gate) (DLDS.Size.SharingChain.frame_goal frame)
    apply EmptyRoute.action_existing
    rw [GuardedContraction.family_action past u v (by rw [head]; simp)]
    exact action
  have outEq : (Output.execute k).state=(Output.phaseWith Output.gate .mde mid).state := by
    simp only [Output.execute,Output.runWith,Output.mue_equal (.refl (SharingFamily.initial k)),mue_complete,beq_self_eq_true,ite_true]
    rfl
  have second : (stage .mde mid).state=(Output.execute k).state := by
    have terminal := ((Output.phase_facts Output.gate .mde mid).2 (Output.mde_complete k mid (.refl _))).1
    apply follow_trace _ _ (outEq.symm ▸ terminal) mid (Output.execute_phases k).1 (.refl _)
    intro s u v rest a past head action
    have next := past.transitive (.step head action (.refl _))
    have frame := trace_frame next (trace_frame firstPath (initial_frame k))
    have inc := trace_formula_incidence (trace_formula_incidence (first_incidence k) firstPath) next
    exact ordinary_accepted (EmptyRoute.action_existing .mde _ _ _ _ action)
      (frame_valid frame inc (Output.mde_every_prefix_ready next)) (DLDS.Size.SharingChain.frame_goal frame)
  change (stage .mde (stage .mue base).state).state.graph=_
  rw [first,second]

end DLDS.Compression.ContractionScan

namespace DLDS.Compression
open Fusion SharingFamily SharingFamily.Prefix DLDS.Size.SharingFamily Ancestry.AncestrySchedule
open ContractionScan

/-- Along both phases of the sharing family every selected pair admits its ordinary writer. -/
theorem compressRules_sharing (k : Nat) :
    compressRules (DLDS.Size.SharingFamily.tree k)=DLDS.Compression.compressPairwise (DLDS.Size.SharingFamily.tree k) := by
  rw [_root_.DLDS.Size.SharingFamily.compressPairwise_output]
  let base := SharingFamily.initial k
  let mid := (Ancestry.AncestrySchedule.runPhase .mue base).state
  let stage := fun ph (s : State) => DistinctUses.scanWith ph (rulesStep ph) s [] (pending ph s.graph)
  have acceptedOrdinary (ph : Phase) (s : State) (u v : Vertex) (a : Adaptive.Action s)
      (chosen : EmptyRoute.action ph s u v = some a) : rulesStep ph s u v = .ok a := by
    simp [rulesStep, chosen, Option.orElse, Option.elim]
  have firstPath := (Ancestry.AncestrySchedule.mue_output k).1
  have first : (stage .mue base).state=mid := by
    apply follow_trace _ _ (Ancestry.AncestrySchedule.mue_output k).2.1 base firstPath (.refl _)
    intro s u v rest a past head action
    apply acceptedOrdinary
    apply EmptyRoute.action_existing
    rw [GuardedContraction.family_action past u v (by rw [head]; simp)]
    exact action
  have outEq : (Output.execute k).state=(Output.phaseWith Output.gate .mde mid).state := by
    simp only [Output.execute,Output.runWith,Output.mue_equal (.refl (SharingFamily.initial k)),mue_complete,beq_self_eq_true,ite_true]
    rfl
  have second : (stage .mde mid).state=(Output.execute k).state := by
    have terminal := ((Output.phase_facts Output.gate .mde mid).2 (Output.mde_complete k mid (.refl _))).1
    apply follow_trace _ _ (outEq.symm ▸ terminal) mid (Output.execute_phases k).1 (.refl _)
    intro s u v rest a past head action
    apply acceptedOrdinary
    exact EmptyRoute.action_existing .mde _ _ _ _ action
  change (stage .mde (stage .mue base).state).state.graph=_
  rw [first,second]

end DLDS.Compression

namespace DLDS.Compression.ContractionScan
open DLDS.Flow Routes ProductionRows Fusion SharingFamily SharingFamily.Prefix
open DLDS.Compression.SharingDependencyCoherence DLDS.Flow.AuthorizedDependencyCoherence
open DLDS.Size.SharingFamily Ancestry.AncestrySchedule
open private coherent_routes from DLDS.Compression.SharingPaths.StrictCertificate

theorem _root_.DLDS.Size.SharingFamily.compress_eq_compressRules (k : Nat) :
    compress (DLDS.Size.SharingFamily.tree k) = compressRules (DLDS.Size.SharingFamily.tree k) := by
  apply compress_eq_compressRules_of_accepted
  unfold accepted
  rw [compressRules_sharing, DLDS.Size.SharingFamily.compressPairwise_output]
  exact Bool.and_eq_true_iff.mpr ⟨(validB_iff _).mpr (completed_valid k), Output.original_goal k⟩

theorem _root_.DLDS.Size.SharingFamily.compressed_output (k : Nat) : compress (DLDS.Size.SharingFamily.tree k)=(Output.execute k).state.graph := by
  rw [DLDS.Size.SharingFamily.compress_eq_compressRules, compressRules_sharing,
    DLDS.Size.SharingFamily.compressPairwise_output]

theorem _root_.DLDS.Size.SharingFamily.compressPairwise_exact_routes (k : Nat) :
    let t := DLDS.Size.SharingFamily.tree k
    let g := compressPairwise t
    let c := graphCertificate g
    2^k≤t.nodeCount ∧ DLDS.Size.graphSize g≤DLDS.Size.SharingPaths.sizePolynomial k ∧
      DLDS.Size.routeCount c≤_root_.DLDS.Size.SharingChain.sparseRouteBound k ∧ Valid g ∧
      (∀ pos∈Positions.positions g,Positions.check (ProductionRows.kernel (productions g)) g c pos=true) ∧
      DLDS.hasGoal t.conclusion g=true ∧ DLDS.NaturalDeduction.Derives [] t.conclusion := by
  dsimp only
  rw [DLDS.Size.SharingFamily.compressPairwise_output]
  have valid := completed_valid k
  have goal := Output.original_goal k
  obtain ⟨v,hv,terminal,hf⟩ := (Goal.hasRoot_iff ..).mp goal
  have derivation := valid_derivable valid v ⟨hv,List.isEmpty_iff.mp terminal⟩
  have count := coherent_routes _ valid (completed_full_coherent k)
  have words := DLDS.Size.SharingChain.word_total_of_ancestry k _ (DLDS.Size.SharingPaths.combinedRoutes_ancestry_bound k)
  exact ⟨DLDS.Size.SharingChain.input_exponential k, DLDS.Size.SharingPaths.combinedRoutes_graph_size_bound k,
    count.trans (Nat.mul_le_mul (DLDS.Flow.Size.hc_nodes_polynomial k) (Nat.add_le_add_left words 1)),
    valid, DLDS.Size.SharingFamily.strict_checks valid, goal, hf ▸ derivation⟩

theorem _root_.DLDS.Size.SharingFamily.compressed_exact_routes (k : Nat) :
    let t := DLDS.Size.SharingFamily.tree k
    let g := compress t
    let c := graphCertificate g
    2^k≤t.nodeCount ∧ DLDS.Size.graphSize g≤DLDS.Size.SharingPaths.sizePolynomial k ∧
      DLDS.Size.routeCount c≤_root_.DLDS.Size.SharingChain.sparseRouteBound k ∧ Valid g ∧
      (∀ pos∈Positions.positions g,Positions.check (ProductionRows.kernel (productions g)) g c pos=true) ∧
      DLDS.hasGoal t.conclusion g=true ∧ DLDS.NaturalDeduction.Derives [] t.conclusion := by
  dsimp only
  rw [DLDS.Size.SharingFamily.compressed_output]
  have valid := completed_valid k
  have goal := Output.original_goal k
  obtain ⟨v,hv,terminal,hf⟩ := (Goal.hasRoot_iff ..).mp goal
  have derivation := valid_derivable valid v ⟨hv,List.isEmpty_iff.mp terminal⟩
  have count := coherent_routes _ valid (completed_full_coherent k)
  have words := DLDS.Size.SharingChain.word_total_of_ancestry k _ (DLDS.Size.SharingPaths.combinedRoutes_ancestry_bound k)
  exact ⟨DLDS.Size.SharingChain.input_exponential k, DLDS.Size.SharingPaths.combinedRoutes_graph_size_bound k,
    count.trans (Nat.mul_le_mul (DLDS.Flow.Size.hc_nodes_polynomial k) (Nat.add_le_add_left words 1)),
    valid, DLDS.Size.SharingFamily.strict_checks valid, goal, hf ▸ derivation⟩

end DLDS.Compression.ContractionScan
