import DLDS.NonHamiltonicity.GraphProof.PathContextCatalogue

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
open PathGraph (Within schemaList Free free_append)
variable (relation : Nat → Nat → Bool)

/-- Each undirected edge is queried once, at its increasing endpoint pair. -/
def pairs (n : Nat) : List (Nat × Nat) :=
  ((List.range' 1 n).product (List.range' 1 n)).filter fun (u,v) => decide (u<v) && relation u v

def source (n : Nat) : SourceGraphData := ⟨n,List.range' 1 n,pairs relation n,true⟩

def graphEdge (n : Nat) (u v : Nat) : Bool := decide (sourceEdge (source relation n) u v)

theorem mem_pairs (n u v : Nat) :
    (u,v) ∈ pairs relation n ↔ 1 ≤ u ∧ u ≤ n ∧ 1 ≤ v ∧ v ≤ n ∧ u < v ∧ relation u v=true := by
  simp [pairs,List.mem_range'_1]
  simp only [Nat.add_comm 1 n,Nat.lt_succ_iff]
  tauto

theorem source_checked (n : Nat) (enough : 3 ≤ n) : graphCheckB (source relation n)=true := by
 apply decide_eq_true
 refine ⟨enough,rfl,rfl,?_,?_⟩
 · rintro ⟨u,v⟩ he
   obtain ⟨a,b,c,d,lt,_⟩ := (mem_pairs relation n u v).mp he
   exact ⟨a,b,c,d,lt.ne⟩
 · change ((pairs relation n).map normalizedEdge).Nodup
   have eq : (pairs relation n).map normalizedEdge = pairs relation n := by
     conv_rhs => rw [← List.map_id (pairs relation n)]
     apply List.map_congr_left
     rintro ⟨u,v⟩ hm
     have lt := ((mem_pairs relation n u v).mp hm).2.2.2.2.1
     simp [normalizedEdge,lt.le]
   rw [eq]
   have nd : (List.range' 1 n).Nodup := List.nodup_range' ..
   exact (nd.product nd).filter _

theorem source_edge (n u v : Nat) : sourceEdge (source relation n) u v ↔ graphEdge relation n u v=true :=
  by simp [graphEdge]

def Allowed (n : Nat) (f : Formula) : Prop :=
 ∃ w ∈ schemaList n, formulaCheckB (source relation n) f w=true

theorem allowed_cases (n i : Nat) (hi : Within n i) : Allowed relation n (choices i (vertices n)) := by
 refine ⟨.cases i (vertices n),?_,?_⟩
 · simp only [PathGraph.schemaList,List.mem_append,List.mem_map]
   exact Or.inl (Or.inl (Or.inl (Or.inl ⟨i,(vertices_member n i).mpr hi,rfl⟩)))
 · simp only [formulaCheckB,checkedFormula,choices,formulaEqB_iff,Bool.and_eq_true,decide_eq_true_eq]
   refine ⟨trivial,hi.1,hi.2,?_⟩
   rw [vertices_reverse]
   exact List.reverse_perm _
theorem allowed_totality (n i : Nat) (hi : Within n i) : Allowed relation n (totality i) := by
 refine ⟨.totality i,?_,?_⟩
 · simp only [PathGraph.schemaList,List.mem_append,List.mem_map]
   exact Or.inl (Or.inl (Or.inl (Or.inr ⟨i,(vertices_member n i).mpr hi,rfl⟩)))
 · simp [formulaCheckB,checkedFormula,totality,formulaEqB_iff,WitnessValid,source,hi.1,hi.2]
theorem allowed_repeat (n i j v : Nat) (hi : Within n i) (hj : Within n j)
 (hv : Within n v) (different : i≠j) : Allowed relation n (position i v >> (position j v >> result)) := by
 refine ⟨.repeatVertex i j v,?_,?_⟩
 · apply List.mem_append_left
   apply List.mem_append_left
   apply List.mem_append_right
   exact List.mem_flatMap.mpr ⟨i,(vertices_member n i).mpr hi,
     List.mem_flatMap.mpr ⟨j,(vertices_member n j).mpr hj,
       List.mem_map.mpr ⟨v,(vertices_member n v).mpr hv,rfl⟩⟩⟩
 · simp [formulaCheckB,checkedFormula,position,result,formulaEqB_iff,WitnessValid,source,
     hi.1,hi.2,hj.1,hj.2,hv.1,hv.2,different]
theorem allowed_nonedge (n i u v : Nat) (hi : Within n i) (hu : Within n u)
 (hv : Within n v) (missing : graphEdge relation n u v=false) :
 Allowed relation n (position i u >> (position (i+1) v >> result)) := by
 refine ⟨.nonedge i u v false,?_,?_⟩
 · apply List.mem_append_left
   apply List.mem_append_right
   exact List.mem_flatMap.mpr ⟨i,(vertices_member n i).mpr hi,
     List.mem_flatMap.mpr ⟨u,(vertices_member n u).mpr hu,
       List.mem_map.mpr ⟨v,(vertices_member n v).mpr hv,rfl⟩⟩⟩
 · have absent : ¬sourceEdge (source relation n) u v := by
     rw [source_edge relation n u v,missing]; decide
   simp [formulaCheckB,checkedFormula,position,result,formulaEqB_iff,WitnessValid,source,
     hi.1,hi.2,hu.1,hu.2,hv.1,hv.2]
   exact absent
theorem allowed_alias (n v : Nat) (hv : Within n v) :
 Allowed relation n (position 1 v >> position (n+1) v) := by
 refine ⟨.closingAlias v,?_,?_⟩
 · apply List.mem_append_right
   exact List.mem_map.mpr ⟨v,(vertices_member n v).mpr hv,rfl⟩
 · simp [formulaCheckB,checkedFormula,position,formulaEqB_iff,WitnessValid,source,hv.1,hv.2]


end DLDS.NonHamiltonicity
