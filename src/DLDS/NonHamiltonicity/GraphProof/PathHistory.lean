import DLDS.NonHamiltonicity.GraphProof.PathDerivation

 

namespace DLDS.NonHamiltonicity.GraphProof.PathGraph
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional

def IntervalHistory (preceding : List Nat) (current : Nat) : Prop :=
 (∀ v, v ∈ preceding++[current] ↔
   min (preceding.headD current) current ≤ v ∧ v ≤ max (preceding.headD current) current) ∧
 preceding.length = max (preceding.headD current) current - min (preceding.headD current) current

theorem singleton_history (current : Nat) : IntervalHistory [] current := by
 simp [IntervalHistory]
 omega

theorem extend_history (preceding : List Nat) (current next : Nat)
 (before : IntervalHistory preceding current)
 (edge : adjacent current next=true) (fresh : next ∉ preceding++[current]) :
 IntervalHistory (preceding++[current]) next := by
 have endpoints : current+1=next ∨ next+1=current := by
   simpa only [adjacent,Bool.or_eq_true,beq_iff_eq] using edge
 have outside : ¬ (min (preceding.headD current) current ≤ next ∧ next ≤ max (preceding.headD current) current) :=
   fun h => fresh ((before.1 next).mpr h)
 have head : (preceding++[current]).headD next=preceding.headD current := by
   cases preceding <;> rfl
 constructor
 · intro v
   change (v ∈ (preceding++[current])++[next]) ↔ _
   rw [List.mem_append,before.1,List.mem_singleton,head]
   simp only [Nat.min_def,Nat.max_def] at *
   split_ifs at * <;> omega
 · simp only [List.length_append,List.length_singleton,head]
   have length := before.2
   simp only [Nat.min_def,Nat.max_def] at *
   split_ifs at * <;> omega

theorem closing_not_adjacent (n : Nat) (preceding : List Nat) (current : Nat)
 (enough : 3≤n) (dimension : preceding.length+1=n)
 (history : IntervalHistory preceding current) :
 adjacent current (preceding.headD current)=false := by
 apply Bool.eq_false_iff.mpr
 intro h
 have adjacent : current+1=preceding.headD current ∨ preceding.headD current+1=current := by
   simpa only [adjacent,Bool.or_eq_true,beq_iff_eq] using h
 have length := history.2
 omega

def source (n : Nat) : SourceGraphData :=
 ⟨n,List.range' 1 n,(List.range' 1 (n-1)).map (fun v => (v,v+1)),true⟩

theorem source_edge (n u v : Nat) (hu : 1≤u ∧ u≤n) (hv : 1≤v ∧ v≤n) :
 sourceEdge (source n) u v ↔ adjacent u v=true := by
 simp only [sourceEdge,source,List.mem_map,adjacent,Bool.or_eq_true,beq_iff_eq,Prod.mk.injEq]
 constructor
 · rintro (⟨a,ha,h1,h2⟩ | ⟨a,ha,h1,h2⟩) <;> omega
 · rintro (h | h)
   · exact Or.inl ⟨u,by simp only [List.mem_range'_1]; omega,rfl,by omega⟩
   · exact Or.inr ⟨v,by simp only [List.mem_range'_1]; omega,rfl,by omega⟩

theorem source_checked (n : Nat) (enough : 3≤n) : graphCheckB (source n)=true := by
 apply decide_eq_true
 refine ⟨enough,rfl,rfl,?_,?_⟩
 · intro e he
   obtain ⟨v,hv,rfl⟩ := List.mem_map.mp he
   simp only [List.mem_range'] at hv
   change 1 ≤ v ∧ v ≤ n ∧ 1 ≤ v+1 ∧ v+1 ≤ n ∧ v ≠ v+1
   omega
 · simp only [source,List.map_map]
   change ((List.range' 1 (n-1)).map (fun v => normalizedEdge (v,v+1))).Nodup
   have eq : (fun v : Nat => normalizedEdge (v,v+1))=(fun v => (v,v+1)) := by
     funext v
     simp [normalizedEdge]
   rw [eq]
   apply (List.nodup_range' ..).map
   intro a b same
   exact congrArg Prod.fst same
end DLDS.NonHamiltonicity.GraphProof.PathGraph
