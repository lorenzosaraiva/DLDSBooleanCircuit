import DLDS.Flow.Certificate.CrossCertificate.TwoContexts
import DLDS.NonHamiltonicity.GraphProof.Cases

 

section
namespace DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

def vertices : Nat → List Nat
  | 0 => []
  | n+1 => (n+1)::vertices n

theorem vertices_reverse (n : Nat) : vertices n=(List.range' 1 n).reverse := by
  induction n with
  | zero => rfl
  | succ n ih => simp [vertices,List.range'_1_concat,ih,Nat.add_comm]

theorem vertices_length (n : Nat) : (vertices n).length=n := by
  simp [vertices_reverse]

theorem vertices_member (n v : Nat) : v ∈ vertices n ↔ 1 ≤ v ∧ v ≤ n := by
  simp only [vertices_reverse,List.mem_reverse,List.mem_range'_1]
  omega

def obstruction (i u j v : Nat) : DLDS.NaturalDeduction.Tree :=
  .elim (position i u) (position j v >> result)
    (.hyp (position i u >> (position j v >> result))) (.hyp (position i u))

@[simp] theorem obstruction_formed (i u j v : Nat) :
    (obstruction i u j v).wellFormedB=true := by
  simp [obstruction,DLDS.NaturalDeduction.Tree.wellFormedB,DLDS.NaturalDeduction.Tree.conclusion]
@[simp] theorem obstruction_nodes (i u j v : Nat) :
    (obstruction i u j v).nodeCount=3 := rfl

namespace EmptyGraph
def source (n : Nat) : SourceGraphData := ⟨n,List.range' 1 n,[],true⟩
def branch (n u : Nat) : DLDS.NaturalDeduction.Tree :=
  .intro (position 1 u) result (caseTree 2 (vertices n) (fun v => obstruction 1 u 2 v))
def body (n : Nat) : DLDS.NaturalDeduction.Tree := caseTree 1 (vertices n) (branch n)
def tree (n : Nat) : DLDS.NaturalDeduction.Tree := closeDependencies (body n)

theorem graph_checked (n : Nat) (enough : 3 ≤ n) : graphCheckB (source n)=true := by
  simp [graphCheckB,SourceGraphValid,source,enough]

theorem branch_conclusion (n u : Nat) : (branch n u).conclusion=position 1 u >> result := rfl

theorem branch_formed (n u : Nat) : (branch n u).wellFormedB=true := by
  have inner := caseTree_formed 2 (vertices n) (fun v => obstruction 1 u 2 v)
    (by intros; exact obstruction_formed ..) (by intros; rfl)
  simp [branch,DLDS.NaturalDeduction.Tree.wellFormedB,inner,caseTree_conclusion]

theorem body_formed (n : Nat) : (body n).wellFormedB=true :=
  caseTree_formed 1 (vertices n) (branch n)
    (fun u _ => branch_formed n u) (fun u _ => branch_conclusion n u)

theorem body_conclusion (n : Nat) : (body n).conclusion=result :=
  caseTree_conclusion 1 (vertices n) (branch n)


theorem branch_nodes (n u : Nat) : (branch n u).nodeCount=4*n+4 := by
  simp [branch,DLDS.NaturalDeduction.Tree.nodeCount,caseTree_nodes,vertices_length]
  omega

theorem body_nodes (n : Nat) : (body n).nodeCount=4*n^2+5*n+3 := by
  simp [body,caseTree_nodes,branch_nodes,vertices_length]
  ring

end EmptyGraph

theorem eraseDups_length_le (xs : List Formula) : xs.eraseDups.length ≤ xs.length := by
  exact (List.Nodup.subperm (DLDS.Flow.Semantic.List.eraseDups_nodup' xs)
    (by intro x hx; simpa only [List.mem_eraseDups] using hx)).length_le

theorem dependency_count_le_nodes (t : DLDS.NaturalDeduction.Tree) : t.dependencies.length ≤ t.nodeCount := by
  induction t with
  | hyp f => rfl
  | intro a b t ih =>
      exact (eraseDups_length_le _).trans
        ((List.length_filter_le _ _).trans (ih.trans (by simp [DLDS.NaturalDeduction.Tree.nodeCount])))
  | elim a b t u iht ihu =>
      exact (eraseDups_length_le _).trans
        (by simp only [List.length_append]; simp only [DLDS.NaturalDeduction.Tree.nodeCount]; omega)


theorem vocabulary_le_nodes (t : DLDS.NaturalDeduction.Tree) : (DLDS.Compression.CoherentQuotient.vocabulary t).card ≤ t.nodeCount := by
  have h := List.toFinset_card_le ((DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t).NODES.map Vertex.FORMULA)
  simpa only [DLDS.Compression.CoherentQuotient.vocabulary,List.length_map,
    DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph,DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt_nodes_length] using h

namespace EmptyGraph
theorem tree_nodes_bound (n : Nat) : (tree n).nodeCount ≤ 8*n^2+10*n+6 := by
  have dep := dependency_count_le_nodes (body n)
  have count := closeOver_nodeCount (body n).dependencies (body n)
  change (tree n).nodeCount = _ at count
  rw [body_nodes] at dep count
  omega

theorem tree_height_bound (n : Nat) : (tree n).height ≤ 8*n^2+10*n+6 :=
  (_root_.DLDS.Flow.Semantic.BranchingGrid.NDTree.height_le_nodeCount _).trans (tree_nodes_bound n)

theorem tree_formulas_bound (n : Nat) : (DLDS.Compression.CoherentQuotient.vocabulary (tree n)).card ≤ 8*n^2+10*n+6 :=
  (vocabulary_le_nodes _).trans (tree_nodes_bound n)
end EmptyGraph
end DLDS.NonHamiltonicity.GraphProof

end
section
namespace DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Size.CrossCertificate DLDS.Flow.ProductionFlow

def layer : DLDS.NaturalDeduction.Tree → Nat → List DLDS.NaturalDeduction.Tree
 | t, 0 => [t]
 | .hyp _, _+1 => []
 | .intro _ _ t, d+1 => layer t d
 | .elim _ _ t u, d+1 => layer t d ++ layer u d


theorem layer_contexts (t : DLDS.NaturalDeduction.Tree) (d : Nat) (f : Formula) :
 formulaContexts t d f =
 ((layer t d).filter (fun s => s.conclusion == f) |>.map (fun s => s.dependencies.toFinset)).toFinset := by
 induction d generalizing t with
 | zero =>
   by_cases eq : t.conclusion=f
   · simp [formulaContexts,layer,eq]
   · simp [formulaContexts,layer,eq]
 | succ d ih =>
   cases t with
   | hyp a => simp [layer,formulaContexts]
   | intro a b t => exact ih t
   | elim a b t u => simp [layer,formulaContexts,List.filter_append,List.map_append,ih]


end DLDS.NonHamiltonicity.GraphProof

end
