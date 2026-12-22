import DLDS.NonHamiltonicity.GraphProof.PathHistory

 

namespace DLDS.NonHamiltonicity.GraphProof.PathGraph
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional

def Within (n v : Nat) : Prop := 1≤v ∧ v≤n
/-- Concatenates the position cases, totality assumptions, repeated-vertex schemas, nonedge schemas and closing aliases in that order. -/
def schemaList (n : Nat) : List SchemaWitness :=
 let vs := vertices n
 (vs.map fun i => .cases i vs) ++ (vs.map .totality) ++
 (vs.flatMap fun i => vs.flatMap fun j => vs.map fun v => .repeatVertex i j v) ++
 (vs.flatMap fun i => vs.flatMap fun u => vs.map fun v => .nonedge i u v false) ++
 (vs.map .closingAlias)

def Allowed (n : Nat) (f : Formula) : Prop :=
 ∃ w ∈ schemaList n, formulaCheckB (source n) f w=true

theorem allowed_cases (n i : Nat) (hi : Within n i) : Allowed n (choices i (vertices n)) := by
 refine ⟨.cases i (vertices n),?_,?_⟩
 · simp only [schemaList,List.mem_append,List.mem_map]
   exact Or.inl (Or.inl (Or.inl (Or.inl ⟨i,(vertices_member n i).mpr hi,rfl⟩)))
 · simp only [formulaCheckB,checkedFormula,choices,formulaEqB_iff,Bool.and_eq_true,decide_eq_true_eq]
   refine ⟨trivial,hi.1,hi.2,?_⟩
   rw [vertices_reverse]
   exact List.reverse_perm _
theorem allowed_totality (n i : Nat) (hi : Within n i) : Allowed n (totality i) := by
 refine ⟨.totality i,?_,?_⟩
 · simp only [schemaList,List.mem_append,List.mem_map]
   exact Or.inl (Or.inl (Or.inl (Or.inr ⟨i,(vertices_member n i).mpr hi,rfl⟩)))
 · simp [formulaCheckB,checkedFormula,totality,formulaEqB_iff,WitnessValid,source,hi.1,hi.2]
theorem allowed_repeat (n i j v : Nat) (hi : Within n i) (hj : Within n j)
 (hv : Within n v) (different : i≠j) : Allowed n (position i v >> (position j v >> result)) := by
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
 (hv : Within n v) (missing : adjacent u v=false) :
 Allowed n (position i u >> (position (i+1) v >> result)) := by
 refine ⟨.nonedge i u v false,?_,?_⟩
 · apply List.mem_append_left
   apply List.mem_append_right
   exact List.mem_flatMap.mpr ⟨i,(vertices_member n i).mpr hi,
     List.mem_flatMap.mpr ⟨u,(vertices_member n u).mpr hu,
       List.mem_map.mpr ⟨v,(vertices_member n v).mpr hv,rfl⟩⟩⟩
 · have absent : ¬sourceEdge (source n) u v := by
     rw [source_edge n u v hu hv,missing]; decide
   simp [formulaCheckB,checkedFormula,position,result,formulaEqB_iff,WitnessValid,source,
     hi.1,hi.2,hu.1,hu.2,hv.1,hv.2]
   exact absent
theorem allowed_alias (n v : Nat) (hv : Within n v) :
 Allowed n (position 1 v >> position (n+1) v) := by
 refine ⟨.closingAlias v,?_,?_⟩
 · apply List.mem_append_right
   exact List.mem_map.mpr ⟨v,(vertices_member n v).mpr hv,rfl⟩
 · simp [formulaCheckB,checkedFormula,position,formulaEqB_iff,WitnessValid,source,hv.1,hv.2]

def Free (preceding : List Nat) (f : Formula) : Prop :=
 ∃ v ∈ preceding, f=position (preceding.idxOf v+1) v

theorem free_append (preceding : List Nat) (current : Nat) (absent : current ∉ preceding)
 (f : Formula) (hf : Free (preceding++[current]) f) :
 Free preceding f ∨ f=position (preceding.length+1) current := by
 obtain ⟨v,hv,eq⟩ := hf
 rcases List.mem_append.mp hv with hp | hc
 · exact Or.inl ⟨v,hp,by simpa only [List.idxOf_append_of_mem hp] using eq⟩
 · have same : v=current := List.mem_singleton.mp hc
   subst v
   right
   simpa [List.idxOf_append_of_notMem absent] using eq

theorem free_head (preceding : List Nat) (current : Nat) (nonempty : preceding≠[]) :
 Free preceding (position 1 (preceding.headD current)) := by
 cases preceding with
 | nil => contradiction
 | cons a rest =>
   refine ⟨a,by simp,?_⟩
   simp
end DLDS.NonHamiltonicity.GraphProof.PathGraph
