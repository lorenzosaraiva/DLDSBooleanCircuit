import DLDS.Compression.ContractionScan.Geometry
import DLDS.NaturalDeduction.Ordinary.RootedSupport

 

namespace DLDS.Compression.ContractionScan
open DLDS.Flow DLDS.Flow.Routes DLDS.Size DLDS.Size.CompactProof Fusion SharingFamily
open DLDS.Flow.OccurrenceCoverage HorizontalCompressionInput DLDS.Flow.GridCertificateSoundness
open DLDS.Size.SharingFamily (graphCertificate)

theorem trial_writer {goal phase s u v a} (accepted : trial goal phase s u v=.ok a) :
    Written s a.next u v := by
  obtain act | sep := (trial_origin accepted).1
  · exact empty_writer act
  · obtain ⟨p,_,next⟩ := separate_writer sep
    rw [next]
    exact .deduction p

theorem selected_writer {t phase s u v a} (accepted : selectedStep t phase s u v=.ok a) :
    Written s a.next u v := by
  obtain act | sep := selected_origin accepted
  · exact empty_writer act
  · obtain ⟨p,_,next⟩ := separate_writer sep
    rw [next]
    exact .deduction p

theorem compressPairwise_letter_limits (t : DLDS.NaturalDeduction.Tree) :
    lengthLimit (compressPairwise t) (2*t.nodeCount) ∧ wordColours (compressPairwise t) (2*t.nodeCount) := by
  let cap := fun s : State => 2*(t.nodeCount-s.graph.NODES.length)
  let I := fun s : State => s.graph.NODES.length ≤ t.nodeCount ∧
    Compact.Colours s.graph (cap s) ∧ lengthLimit s.graph (cap s) ∧ wordColours s.graph (cap s)
  have start : I (initial t) := by
    refine ⟨(encodeNDTreeAt_nodes_length ..).le,?_,fun a ha => by contradiction,fun a ha => by contradiction⟩
    intro e he
    rw [ndTreeToGraph_edges_colour_zero t e he]
    exact Nat.zero_le _
  have out := run_invariant I (trial t.conclusion) (initial t) start (by
    intro ph s u v a hp chosen prior
    obtain ⟨nodes,edges,len,words⟩ := prior
    have pair := pending_pair ph s.graph u v hp
    have dec := a.decreases
    have more : cap s + 2 ≤ cap a.next := by dsimp [cap]; omega
    have child : Compact.Colours a.next.graph (cap s+2) ∧ wordColours a.next.graph (cap s+2) := by
      obtain act | sep := (trial_origin chosen).1
      · have ec := DistinctUses.empty_action_colours ph s u v a _ pair.2.2.1 pair.2.2.2.2 edges act
        exact ⟨ec,selected_word_colours ph s u v a _ edges words ec act⟩
      · have ec := DistinctUses.plan_colours s u v a.next _ edges sep
        obtain ⟨p,matched,next⟩ := separate_writer sep
        refine ⟨ec,?_⟩
        rw [next]
        exact deduction_word_colours s u v p _ edges words (DistinctUses.distinct_plan_colours _ _ _ _ _ edges matched)
    exact ⟨dec.le.trans nodes,fun e he => (child.1 e he).trans more,
      fun b hb => (writer_length (trial_writer chosen) _ len b hb).trans more,
      fun b hb c hc => (child.2 b hb c hc).trans more⟩)
  have bound : cap (runTree t).state ≤ 2*t.nodeCount := Nat.mul_le_mul_left _ (Nat.sub_le ..)
  exact ⟨fun a h => (out.2.2.1 a h).trans bound,fun a h c hc => (out.2.2.2 a h c hc).trans bound⟩

theorem letter_limits (t : DLDS.NaturalDeduction.Tree) :
    lengthLimit (compress t) (2*t.nodeCount) ∧ wordColours (compress t) (2*t.nodeCount) := by
  rw [compress_as_run]
  let cap := fun s : State => 2*(t.nodeCount-s.graph.NODES.length)
  let I := fun s : State => s.graph.NODES.length ≤ t.nodeCount ∧
    Compact.Colours s.graph (cap s) ∧ lengthLimit s.graph (cap s) ∧ wordColours s.graph (cap s)
  have start : I (initial t) := by
    refine ⟨(encodeNDTreeAt_nodes_length ..).le,?_,fun a ha => by contradiction,fun a ha => by contradiction⟩
    intro e he
    rw [ndTreeToGraph_edges_colour_zero t e he]
    exact Nat.zero_le _
  have out := run_invariant I (selectedStep t) (initial t) start (by
    intro ph s u v a hp chosen prior
    obtain ⟨nodes,edges,len,words⟩ := prior
    have pair := pending_pair ph s.graph u v hp
    have dec := a.decreases
    have more : cap s + 2 ≤ cap a.next := by dsimp [cap]; omega
    have child : Compact.Colours a.next.graph (cap s+2) ∧ wordColours a.next.graph (cap s+2) := by
      obtain act | sep := selected_origin chosen
      · have ec := DistinctUses.empty_action_colours ph s u v a _ pair.2.2.1 pair.2.2.2.2 edges act
        exact ⟨ec,selected_word_colours ph s u v a _ edges words ec act⟩
      · have ec := DistinctUses.plan_colours s u v a.next _ edges sep
        obtain ⟨p,matched,next⟩ := separate_writer sep
        refine ⟨ec,?_⟩
        rw [next]
        exact deduction_word_colours s u v p _ edges words (DistinctUses.distinct_plan_colours _ _ _ _ _ edges matched)
    exact ⟨dec.le.trans nodes,fun e he => (child.1 e he).trans more,
      fun b hb => (writer_length (selected_writer chosen) _ len b hb).trans more,
      fun b hb c hc => (child.2 b hb c hc).trans more⟩)
  have bound : cap (runWith (selectedStep t) (initial t)).state ≤ 2*t.nodeCount := Nat.mul_le_mul_left _ (Nat.sub_le ..)
  exact ⟨fun a h => (out.2.2.1 a h).trans bound,fun a h c hc => (out.2.2.2 a h c hc).trans bound⟩


theorem complete_rows {g : Graph} (pass : Valid g) :
    (graphCertificate g).rows = g.NODES.map (fun v => (v,_root_.DLDS.Compression.Output.evaluate (productions g) g (stdFuel g) v)) :=
  kernel_memo_eq_spec _ _ pass.1 _

theorem complete_routes {g : Graph} (pass : Valid g) :
    routeCount (graphCertificate g) ≤ g.NODES.length * 2^(g.NODES.map Vertex.FORMULA).toFinset.card * (1+FlowSize.wordTotal g) := by
  unfold routeCount
  rw [complete_rows pass,Nat.mul_assoc]
  simpa only [List.map_map,Function.comp_def] using
    DLDS.Search.Circuit.sum_map_bound g.NODES _ _ (row_dictionary (productions g) g pass.1 (stdFuel g))

theorem compressPairwise_verified (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let d := compressPairwise t
    DLDS.Flow.verifyGoal t.conclusion (DLDS.Encoding.encode ⟨d,productions d,graphCertificate d⟩)=true := by
  obtain ⟨valid,v,root,formula⟩ := compressPairwise_valid t wf closed
  dsimp only
  rw [verifyGoal_encode]
  apply (checkGoal_iff ..).mpr
  exact ⟨(Certificate.check_iff ..).mpr (Certificate.generated_formation _ _ valid),v,root.1,List.isEmpty_iff.mpr root.2,formula⟩

theorem compress_verified (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let d := compress t
    DLDS.Flow.verifyGoal t.conclusion (DLDS.Encoding.encode ⟨d,productions d,graphCertificate d⟩)=true := by
  obtain ⟨valid,v,root,formula⟩ := compress_valid t wf closed
  dsimp only
  rw [verifyGoal_encode]
  apply (checkGoal_iff ..).mpr
  exact ⟨(Certificate.check_iff ..).mpr (Certificate.generated_formation _ _ valid),v,root.1,List.isEmpty_iff.mpr root.2,formula⟩

theorem _root_.DLDS.Compression.compressPairwise_rooted_deduction (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let r := routeCount (graphCertificate (compressPairwise t))
    ∃ rows root, OrdinaryDeduction.RootedAt t.conclusion rows root ∧ (OrdinaryDeduction.cone rows root).card ≤ 1+r*(5+5*r) :=
  DagProof.of_package (compressPairwise_verified t wf closed)

theorem _root_.DLDS.Compression.compress_rooted_deduction (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let r := routeCount (graphCertificate (compress t))
    ∃ rows root, OrdinaryDeduction.RootedAt t.conclusion rows root ∧ (OrdinaryDeduction.cone rows root).card ≤ 1+r*(5+5*r) := by
  by_cases rulesAccepted : accepted t (compressRules t) = true
  ·
    exact DagProof.of_package (compress_verified t wf closed)
  · simp only [compress_eq_compressPairwise_of_not_accepted t rulesAccepted] at *
    exact compressPairwise_rooted_deduction t wf closed
end DLDS.Compression.ContractionScan
