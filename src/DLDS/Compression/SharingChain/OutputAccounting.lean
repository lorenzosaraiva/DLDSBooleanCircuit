import DLDS.Compression.Export.CompactCostBasis
import DLDS.Compression.SharingChain.CompletedScan
import DLDS.Flow.Certificate.ContextCertificate.Bound

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Size.GraphSymbolSize DLDS.Size.CrossCertificate
namespace DLDS.Size.SharingChain

theorem joint_paths_unique (s : State) (u v : Vertex) (z : State)
    (chosen : DLDS.Compression.SharingFamily.joint s u v = some z) : z.graph.PATHS.Nodup := by
  simp only [DLDS.Compression.SharingFamily.joint,Bind.bind,Option.bind] at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    exact DLDS.Flow.Semantic.List.eraseDups_nodup' _

theorem action_paths_unique (phase : Phase) (s : State) (u v : Vertex)
    (a : DLDS.Compression.Adaptive.Action s) (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action phase s u v = some a) :
    a.next.graph.PATHS.Nodup := by
  cases phase with
  | mde =>
    obtain ⟨l,r,model⟩ := DLDS.Compression.Ancestry.Existence.action_model s u v a chosen
    rw [model.1]
    exact DLDS.Flow.Semantic.List.eraseDups_nodup' _
  | mue =>
    unfold DLDS.Compression.Ancestry.AncestrySchedule.action at chosen
    cases hn : DLDS.Compression.Ancestry.AncestrySchedule.next .mue s u v with
    | none => simp [hn] at chosen
    | some out =>
      obtain ⟨name,z⟩ := out
      simp only [hn,Bind.bind,Option.bind] at chosen
      split at chosen
      · cases chosen
        simp only [DLDS.Compression.Ancestry.AncestrySchedule.next] at hn
        split at hn
        · split at hn
          · cases hn
            exact DLDS.Flow.Semantic.List.eraseDups_nodup' _
          · contradiction
        · cases hj : DLDS.Compression.SharingFamily.joint s u v with
          | none => simp [hj] at hn
          | some out =>
            simp only [hj,Option.map_some,Option.some.injEq,Prod.mk.injEq] at hn
            rcases hn with ⟨rfl,rfl⟩
            exact joint_paths_unique s u v out hj
      · contradiction

theorem trace_paths_unique {phase s z} (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace phase s z)
    (unique : s.graph.PATHS.Nodup) : z.graph.PATHS.Nodup := by
  induction trace with
  | refl => exact unique
  | step head chosen tail ih => exact ih (action_paths_unique _ _ _ _ _ chosen)

theorem output_paths_unique (k : Nat) :
    (DLDS.Compression.Output.execute k).state.graph.PATHS.Nodup :=
  trace_paths_unique (DLDS.Compression.Output.execute_phases k).1
    (trace_paths_unique (DLDS.Compression.Ancestry.AncestrySchedule.mue_output k).1 (by simp [DLDS.Compression.SharingFamily.initial,DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph]))


theorem output_word_height (k : Nat) :
    wmax (DLDS.Compression.Output.execute k).state.graph ≤
      h (DLDS.Compression.Output.execute k).state.graph := by
  apply wmax_le
  intro a ha
  have walk := (DLDS.Compression.Output.execute_frame k).realized a ha
  have lev := DLDS.Flow.AuthorizedColourWalk.level (DLDS.Compression.Output.execute_frame k).levels walk
  have bound := level_le _ a.END ((DLDS.Flow.Compact.hc_supported k).2 a ha).2
  omega


theorem word_total_of_ancestry (k A : Nat)
    (paths : (DLDS.Compression.Output.execute k).state.graph.PATHS.length ≤ A) :
    DLDS.Flow.FlowSize.wordTotal (DLDS.Compression.Output.execute k).state.graph ≤ A*(3*k+1) :=
  (DLDS.Search.Circuit.sum_map_bound _ _ _ (DLDS.Flow.Size.hc_path_word_bound k)).trans
    (Nat.mul_le_mul_right _ paths)


end DLDS.Size.SharingChain

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.Ancestry DLDS.Compression.Ancestry.Uniform
namespace DLDS.Size.SharingChain


def sparseAncestryBound (k : Nat) := (_root_.DLDS.Flow.Compact.nodeBudget k)^2*(3*k+2)^2
def sparseRouteBound (k : Nat) := _root_.DLDS.Flow.Compact.nodeBudget k*(1+sparseAncestryBound k*(3*k+1))

theorem ancestry_of_sparse (k : Nat)
    (sparse : DLDS.Size.GraphSymbolSize.SparseWords (DLDS.Compression.Output.execute k).state.graph) :
    (DLDS.Compression.Output.execute k).state.graph.PATHS.length ≤ sparseAncestryBound k := by
  have bound := DLDS.Size.GraphSymbolSize.ancestors_bound_sparse _ (3*k+1) (output_paths_unique k)
    (DLDS.Flow.Compact.hc_supported k).2 sparse (DLDS.Flow.Size.hc_path_word_bound k)
  apply bound.trans
  have nodes := DLDS.Flow.Size.hc_nodes_polynomial k
  dsimp only [sparseAncestryBound,_root_.DLDS.Flow.Compact.nodeBudget]
  gcongr


end DLDS.Size.SharingChain

end
