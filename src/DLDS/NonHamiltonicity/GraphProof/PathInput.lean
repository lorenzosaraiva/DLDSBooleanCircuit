import DLDS.NonHamiltonicity.GraphProof.PathHistory

 

namespace DLDS.NonHamiltonicity.GraphProof.PathGraph
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness

def continues (preceding : List Nat) (current v : Nat) : Bool :=
 decide (v ∉ preceding++[current]) && adjacent current v

theorem continuation_unique (preceding : List Nat) (current : Nat)
 (history : IntervalHistory preceding current) (nonempty : preceding≠[])
 (u v : Nat) (hu : continues preceding current u=true) (hv : continues preceding current v=true) : u=v := by
 simp only [continues,Bool.and_eq_true,decide_eq_true_eq,adjacent,Bool.or_eq_true,beq_iff_eq] at hu hv
 have outsideU : ¬(min (preceding.headD current) current ≤ u ∧ u ≤ max (preceding.headD current) current) :=
   fun h => hu.1 ((history.1 u).mpr h)
 have outsideV : ¬(min (preceding.headD current) current ≤ v ∧ v ≤ max (preceding.headD current) current) :=
   fun h => hv.1 ((history.1 v).mpr h)
 have positive : 1≤preceding.length := by cases preceding <;> simp_all
 have length := history.2
 simp only [Nat.min_def,Nat.max_def] at *
 split_ifs at * <;> omega

theorem sparse_sum (xs : List Nat) (f : Nat → Nat) (p : Nat → Bool) (base extra : Nat)
 (pointwise : ∀ x ∈ xs, f x ≤ base + if p x then extra else 0) :
 (xs.map f).sum ≤ xs.length*base+(xs.filter p).length*extra := by
 induction xs with
 | nil => simp
 | cons x xs ih =>
   have first := pointwise x (by simp)
   have rest := ih (fun a ha => pointwise a (by simp [ha]))
   cases eq : p x <;> simp [eq] at first ⊢ <;> nlinarith

theorem continuation_count (n : Nat) (preceding : List Nat) (current : Nat)
 (history : IntervalHistory preceding current) (nonempty : preceding≠[]) :
 ((vertices n).filter (continues preceding current)).length≤1 := by
 have original : (vertices n).Nodup := by
   rw [vertices_reverse]
   exact List.nodup_reverse.mpr (List.nodup_range' 1)
 have nd := original.filter (continues preceding current)
 have unique : ∀ u ∈ (vertices n).filter (continues preceding current),
   ∀ v ∈ (vertices n).filter (continues preceding current), u=v := by
   intro u hu v hv
   exact continuation_unique preceding current history nonempty u v
     (List.mem_filter.mp hu).2 (List.mem_filter.mp hv).2
 cases eq : (vertices n).filter (continues preceding current) with
 | nil => simp
 | cons a xs =>
   rw [eq] at nd
   have empty : xs=[] := by
     apply List.eq_nil_iff_forall_not_mem.mpr
     intro b hb
     have same := unique a (by simp [eq]) b (by simp [eq,hb])
     have notmem := (List.nodup_cons.mp nd).1
     exact notmem (same ▸ hb)
   simp [empty]

theorem branch_nodes_linear (n fuel : Nat) (preceding : List Nat) (current : Nat)
 (history : IntervalHistory preceding current) (nonempty : preceding≠[]) :
 (branch n fuel preceding current).nodeCount ≤ (4*n+4)*fuel+8 := by
 induction fuel generalizing preceding current with
 | zero => simp [branch,closing,obstruction,DLDS.NaturalDeduction.Tree.nodeCount]
 | succ fuel ih =>
   let children := fun v =>
     if v ∈ preceding++[current] then obstruction ((preceding++[current]).idxOf v+1) v (preceding.length+2) v
     else if adjacent current v then branch n fuel (preceding++[current]) v
     else obstruction (preceding.length+1) current (preceding.length+2) v
   have pointwise : ∀ v ∈ vertices n, (children v).nodeCount+1 ≤
     4 + if continues preceding current v then (4*n+4)*fuel+8 else 0 := by
     intro v hv
     by_cases prior : v ∈ preceding++[current]
     · simp only [children,if_pos prior]
       simp [continues,prior,obstruction,DLDS.NaturalDeduction.Tree.nodeCount]
     · by_cases edge : adjacent current v=true
       · have h := ih (preceding++[current]) v (extend_history preceding current v history edge prior) (by simp)
         simp only [children,if_neg prior,if_pos edge,continues,decide_eq_true prior,Bool.true_and,edge,ite_true]
         omega
       · simp only [children,if_neg prior,if_neg edge]
         simp [continues,prior,edge,obstruction,DLDS.NaturalDeduction.Tree.nodeCount]
   have sum := sparse_sum (vertices n) (fun v => (children v).nodeCount+1)
     (continues preceding current) 4 ((4*n+4)*fuel+8) pointwise
   have count := continuation_count n preceding current history nonempty
   simp only [vertices_length] at sum
   have result : (branch n (fuel+1) preceding current).nodeCount =
     4 + ((vertices n).map (fun v => (children v).nodeCount+1)).sum := by
     simp only [branch,DLDS.NaturalDeduction.Tree.nodeCount,caseTree_nodes,children,Nat.add_assoc,Nat.reduceAdd]
     omega
   rw [result]
   have scaled := Nat.mul_le_mul_right ((4*n+4)*fuel+8) count
   simp only [Nat.one_mul] at scaled
   nlinarith

theorem branch_nodes_root (n fuel current : Nat) :
 (branch n fuel [] current).nodeCount ≤ (n+1)*((4*n+4)*fuel+8) := by
 cases fuel with
 | zero => simp [branch,closing,obstruction,DLDS.NaturalDeduction.Tree.nodeCount] <;> omega
 | succ fuel =>
   let children := fun v =>
     if v ∈ [current] then obstruction ([current].idxOf v+1) v 2 v
     else if adjacent current v then branch n fuel [current] v
     else obstruction 1 current 2 v
   have pointwise : ∀ v ∈ vertices n,
     (children v).nodeCount+1 ≤ (4*n+4)*fuel+9 := by
     intro v hv
     dsimp only [children]
     split_ifs with prior edge
     · simp [obstruction,DLDS.NaturalDeduction.Tree.nodeCount] <;> omega
     · have h := branch_nodes_linear n fuel [current] v
         (extend_history [] current v (singleton_history current) edge prior) (by simp)
       omega
     · simp [obstruction,DLDS.NaturalDeduction.Tree.nodeCount] <;> omega
   have bound := List.sum_le_sum pointwise
   have result : (branch n (fuel+1) [] current).nodeCount =
     4 + ((vertices n).map (fun v => (children v).nodeCount+1)).sum := by
     simp only [branch,List.length_nil,List.nil_append,zero_add,DLDS.NaturalDeduction.Tree.nodeCount,caseTree_nodes,children,Nat.add_assoc,Nat.reduceAdd]
     omega
   rw [result]
   have bound : ((vertices n).map (fun v => (children v).nodeCount+1)).sum ≤
       n*((4*n+4)*fuel+9) := by simpa [vertices_length] using bound
   nlinarith

theorem body_nodes_bound (n : Nat) :
 (body n).nodeCount ≤ 3+n*((n+1)*((4*n+4)*n+8)+1) := by
 have pointwise : ∀ v ∈ vertices n,
   (branch n (n-1) [] v).nodeCount+1 ≤ (n+1)*((4*n+4)*n+8)+1 := by
   intro v hv
   have bound := branch_nodes_root n (n-1) v
   have sub : n-1≤n := Nat.sub_le _ _
   have scaled := Nat.mul_le_mul_left (n+1) (Nat.add_le_add_right (Nat.mul_le_mul_left (4*n+4) sub) 8)
   omega
 have bound := List.sum_le_sum pointwise
 simpa [body,caseTree_nodes,vertices_length] using Nat.add_le_add_left bound 3

theorem tree_nodes_bound (n : Nat) : (tree n).nodeCount≤32*(n+1)^4 := by
 have body := body_nodes_bound n
 have deps := DLDS.NonHamiltonicity.GraphProof.dependency_count_le_nodes (PathGraph.body n)
 have count := DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding.closeOver_nodeCount (PathGraph.body n).dependencies (PathGraph.body n)
 change (tree n).nodeCount=_ at count
 nlinarith [sq_nonneg (n:ℤ)]

end DLDS.NonHamiltonicity.GraphProof.PathGraph
