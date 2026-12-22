import DLDS.Compression.ContractionScan.Certificate
 

namespace DLDS.Compression.ContractionScan
open Fusion SharingFamily HorizontalCompressionInput DLDS.Size.GraphSymbolSize
open DLDS.Flow.OccurrenceCoverage DLDS.Size DLDS.Flow.Semantic

private theorem scheduler_finished (ph : Phase) (step : Step) (s : State) (sk : List Skip) (todo)
    (clean : (DistinctUses.scanWith ph step s sk todo).skipped=[]) :
    sk=[] ∧ (pending ph s.graph=todo → pending ph (DistinctUses.scanWith ph step s sk todo).state.graph=[]) := by
  fun_induction DistinctUses.scanWith ph step s sk todo with
  | case1 => exact ⟨List.reverse_eq_nil_iff.mp clean,id⟩
  | case2 s sk u v rest seen ih =>
    obtain ⟨rfl,_⟩ := ih clean
    simp [skippedB] at seen
  | case3 s sk u v rest unseen why msg found ih =>
    exact False.elim (List.cons_ne_nil _ _ (ih clean).1)
  | case4 s sk u v rest unseen a found r ih =>
    exact ⟨(ih clean).1,fun _ => (ih clean).2 rfl⟩

private theorem writer_numbers {s z u v} (w : Written s z u v) (prior : (s.graph.NODES.map Vertex.NUMBER).Nodup) :
    (z.graph.NODES.map Vertex.NUMBER).Nodup := by
  cases w with
  | deduction p => exact Preservation.filtered_numbers _ _ _ (Contraction.replacement _ _) rfl prior
  | joint p e => exact Preservation.filtered_numbers _ _ _ (Contraction.replacement _ _) rfl prior
  | source l r => exact Preservation.filtered_numbers _ _ _ (MixedEliminationContraction.replacement _ _) rfl prior

theorem compressPairwise_numbers (t : DLDS.NaturalDeduction.Tree) :
    ((compressPairwise t).NODES.map Vertex.NUMBER).Nodup := by
  apply run_invariant (fun s => (s.graph.NODES.map Vertex.NUMBER).Nodup) (trial t.conclusion) (initial t)
    (encodeNDTreeAt_node_numbers_nodup t 0 1)
  intro _ s u v a _ chosen prior
  exact writer_numbers (trial_writer chosen) prior

theorem output_numbers (t : DLDS.NaturalDeduction.Tree) :
    ((compress t).NODES.map Vertex.NUMBER).Nodup := by
  rw [compress_as_run]
  apply run_invariant (fun s => (s.graph.NODES.map Vertex.NUMBER).Nodup) (selectedStep t) (initial t)
    (encodeNDTreeAt_node_numbers_nodup t 0 1)
  intro _ s u v a _ chosen prior
  exact writer_numbers (selected_writer chosen) prior

theorem _root_.DLDS.Compression.compressPairwise_vertex_bound (t : DLDS.NaturalDeduction.Tree) (clean : (runTree t).skipped=[]) :
    (compressPairwise t).NODES.length ≤ (h (compressPairwise t)+1)*m (compressPairwise t) := by
  let ph := fun p (s : State) => DistinctUses.scanWith p (trial t.conclusion p) s [] (pending p s.graph)
  have last : (ph .mde (ph .mue (initial t)).state).skipped=[] := (List.append_eq_nil_iff.mp clean).2
  have empty := (scheduler_finished _ _ _ _ _ last).2 rfl
  have unique := (compressPairwise_numbers t).of_map Vertex.NUMBER
  exact nodes_bound _ unique (separated_of_no_pending _ unique empty)

/-- A graph with one vertex per occupied level and formula has the indicated vertex bound. -/
theorem _root_.DLDS.Compression.compress_vertex_bound (t : DLDS.NaturalDeduction.Tree)
    (separated : Roles (compress t)) :
    (compress t).NODES.length ≤ (h (compress t)+1)*m (compress t) :=
  nodes_bound _ ((output_numbers t).of_map Vertex.NUMBER) separated

end DLDS.Compression.ContractionScan
