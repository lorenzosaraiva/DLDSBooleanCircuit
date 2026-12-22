import DLDS.NonHamiltonicity.CoveringProof.Equivalence
import DLDS.NonHamiltonicity.CoveringProof.ShortTrees
import DLDS.NonHamiltonicity.SchemaWitness.Counting

 

namespace DLDS.NonHamiltonicity.Covering
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
open PathGraph (Within)

private theorem clique_isolate (n : Nat) (v : Nat) : ¬sourceEdge (source (CliqueIsolate.adjacent n) n) n v := by
  simp only [sourceEdge, source,mem_pairs,CliqueIsolate.adjacent,decide_eq_true_eq]
  omega

private def cliqueGraph (n : Nat) (enough : 3≤n) : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph where
  n := n
  atLeastThree := enough
  edge := fun u v => CliqueIsolate.adjacent n u v=true
  symmetric := by simp only [CliqueIsolate.adjacent,decide_eq_true_eq]; grind
  irreflexive := by simp [CliqueIsolate.adjacent]

local instance (n v : Nat) : Decidable (Within n v) := inferInstanceAs (Decidable (1≤v ∧ v≤n))

private theorem small_closed {n : Nat} (edge : Nat → Nat → Bool) (pos : 1≤n) (fs : List Formula)
    (allowed : ∀ f∈fs, Allowed edge n f)
    (check : ∀ f∈(body edge n).dependencies, f∈fs) :
    ClosedProof (naiveTree edge n) (goal edge n) := by
  refine ⟨closeOver_wellFormed _ _ (body_formed edge n pos),?_,?_⟩
  · apply List.eq_nil_iff_forall_not_mem.mpr
    intro f live
    obtain ⟨mem,missing⟩ := (mem_closeOver_dependencies _ _ f).mp live
    exact missing (List.mem_append_left _ (schema_contains _ _ (allowed f (check f mem))))
  · rw [naiveTree,closeOver_conclusion,curry_eq_chain]
    exact congrArg (chain _) (caseTree_conclusion ..)

private theorem clique_naive (k : Nat) :
    let edge := CliqueIsolate.adjacent (k+1)
    ClosedProof (naiveTree edge (k+1)) (goal edge (k+1)) := by
  by_cases enough : 3≤k+1
  · classical
    let n := k+1
    let g := cliqueGraph n enough
    have same : adjacency g=CliqueIsolate.adjacent n := by
      funext u v
      simp [adjacency,g,cliqueGraph]
    have short := close_checked (isolated_body_checked (CliqueIsolate.adjacent n) n n
      (show Within n n from ⟨by omega,le_rfl⟩) (fun v _ => clique_isolate n v))
    have derives : DLDS.NaturalDeduction.Derives [] (graphGoal g) := by
      rw [graphGoal_eq,same]
      exact extracted_certificate_sound short.1.formed short.1.conclusion short.1.closed
    have large := naive_checked g ((derivable_iff g).mp derives)
    rw [graphGoal_eq,same] at large
    exact ⟨large.1,large.2.1,large.2.2⟩
  · have small : k=0 ∨ k=1 := by omega
    rcases small with rfl|rfl
    · apply small_closed _ (by decide) [choices 1 (vertices 1),totality 1,position 1 1 >> position 2 1,
        position 1 1 >> (position 2 1 >> result)]
      · intro f hf
        simp only [List.mem_cons,List.not_mem_nil,or_false] at hf
        rcases hf with rfl|rfl|rfl|rfl
        · exact allowed_cases _ _ _ (by decide)
        · exact allowed_totality _ _ _ (by decide)
        · exact allowed_alias _ _ _ (by decide)
        · exact allowed_nonedge _ _ 1 1 1 (by decide) (by decide) (by decide) (by decide)
      · intro f hf
        simp [body,branch,PathGraph.closing,obstruction,caseTree,applyCases,vertices,DLDS.NaturalDeduction.Tree.dependencies,
          List.mem_eraseDups,bne_iff_ne] at hf ⊢
        grind
    · apply small_closed _ (by decide) [choices 1 (vertices 2),choices 2 (vertices 2),
        totality 1,totality 2,position 1 1 >> (position 2 1 >> result),
        position 1 2 >> (position 2 2 >> result),position 1 1 >> (position 2 2 >> result),
        position 1 2 >> (position 2 1 >> result)]
      · intro f hf
        simp only [List.mem_cons,List.not_mem_nil,or_false] at hf
        rcases hf with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl
        · exact allowed_cases _ _ _ (by decide)
        · exact allowed_cases _ _ _ (by decide)
        · exact allowed_totality _ _ _ (by decide)
        · exact allowed_totality _ _ _ (by decide)
        · exact allowed_repeat _ _ _ _ _ (by decide) (by decide) (by decide) (by decide)
        · exact allowed_repeat _ _ _ _ _ (by decide) (by decide) (by decide) (by decide)
        · exact allowed_nonedge _ _ 1 1 2 (by decide) (by decide) (by decide) (by decide)
        · exact allowed_nonedge _ _ 1 2 1 (by decide) (by decide) (by decide) (by decide)
      · intro f hf
        simp [body,branch,PathGraph.closing,obstruction,caseTree,applyCases,vertices,DLDS.NaturalDeduction.Tree.dependencies,
          CliqueIsolate.adjacent,List.mem_eraseDups,bne_iff_ne] at hf ⊢
        grind

/-- Compares the two specified witnesses for the covering formula on a clique with an isolated vertex. -/
theorem clique_witness_gap (k : Nat) :
    let n := k+1
    let edge := CliqueIsolate.adjacent n
    let f := goal edge n
    let large := naiveTree edge n
    let short := isolatedTree edge n n
    ClosedProof large f ∧ k.factorial≤large.nodeCount ∧
      ClosedProof short f ∧ short.nodeCount≤3*n^3+9*n^2+9*n+3 := by
  let n := k+1
  let edge := CliqueIsolate.adjacent n
  have bound := (schema_clique_factorial_nodes k).1
  change k.factorial≤(closeOver (schemaContext edge n) (body edge n)).nodeCount at bound
  rw [closeOver_nodeCount] at bound
  have big : k.factorial≤(naiveTree edge n).nodeCount := by
    rw [naiveTree,closeOver_nodeCount,context,List.length_append]
    omega
  have checked := isolated_body_checked edge n n (show Within n n from ⟨by omega,le_rfl⟩)
    (fun v _ => clique_isolate n v)
  exact ⟨clique_naive k,big,(close_checked checked).1,isolated_nodes ..⟩

end DLDS.NonHamiltonicity.Covering
