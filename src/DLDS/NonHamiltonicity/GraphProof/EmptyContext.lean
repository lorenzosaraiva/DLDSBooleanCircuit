import DLDS.NonHamiltonicity.GraphProof.EmptyProof

 

namespace DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

def witnessFrom (data : SourceGraphData) (schemas : List SchemaWitness) (f : Formula) : SchemaWitness :=
  (schemas.find? fun w => formulaCheckB data f w).getD .invalid

theorem witnessFrom_checked (data : SourceGraphData) (schemas : List SchemaWitness) (f : Formula)
    (present : ∃ w ∈ schemas, formulaCheckB data f w=true) :
    formulaCheckB data f (witnessFrom data schemas f)=true := by
  cases found : schemas.find? (fun w => formulaCheckB data f w) with
  | none =>
      obtain ⟨w,hw,good⟩ := present
      have no := List.find?_eq_none.mp found w hw
      simp [good] at no
  | some w =>
      simpa only [witnessFrom,found,Option.getD_some] using List.find?_some found

theorem context_checked_from_schemas (data : SourceGraphData) (schemas : List SchemaWitness)
    (context : List Formula)
    (present : ∀ f ∈ context, ∃ w ∈ schemas, formulaCheckB data f w=true) :
    contextCheckB data context (context.map (witnessFrom data schemas))=true := by
  induction context with
  | nil => rfl
  | cons f fs ih =>
      simp only [List.map_cons,contextCheckB,Bool.and_eq_true]
      exact ⟨witnessFrom_checked data schemas f (present f (by simp)),
        ih (fun a ha => present a (by simp [ha]))⟩

theorem curry_eq_chain (fs : List Formula) (f : Formula) : curry fs f=chain fs f := by
  induction fs with
  | nil => rfl
  | cons a fs ih => simp [curry,chain,ih]

namespace EmptyGraph
def schemas (n : Nat) : List SchemaWitness :=
  [.cases 1 (vertices n),.cases 2 (vertices n),.totality 1,.totality 2] ++
    (vertices n).flatMap fun u => (vertices n).map fun v => .nonedge 1 u v false

def contextWitnesses (n : Nat) : List SchemaWitness :=
  (body n).dependencies.map (witnessFrom (source n) (schemas n))

theorem cases_checked (n i : Nat) (lo : 1 ≤ i) (hi : i ≤ n) :
    formulaCheckB (source n) (choices i (vertices n)) (.cases i (vertices n))=true := by
  have complete : (vertices n).Perm (List.range' 1 n) := by
    rw [vertices_reverse]
    exact List.reverse_perm _
  simp [formulaCheckB,checkedFormula,choices,WitnessValid,source,lo,hi,complete]

theorem totality_checked (n i : Nat) (lo : 1 ≤ i) (hi : i ≤ n) :
    formulaCheckB (source n) (totality i) (.totality i)=true := by
  simp [formulaCheckB,checkedFormula,totality,WitnessValid,source,lo,hi]

theorem obstruction_checked (n u v : Nat)
    (hu : u ∈ vertices n) (hv : v ∈ vertices n) (enough : 3 ≤ n) :
    formulaCheckB (source n) (position 1 u >> (position 2 v >> result))
      (.nonedge 1 u v false)=true := by
  have ub := (vertices_member n u).mp hu
  have vb := (vertices_member n v).mp hv
  simp [formulaCheckB,checkedFormula,position,result,WitnessValid,source,sourceEdge,ub,vb]
  omega

theorem body_context_witnesses (n : Nat) (enough : 3 ≤ n) (f : Formula)
    (member : f ∈ (body n).dependencies) :
    ∃ w ∈ schemas n, formulaCheckB (source n) f w=true := by
  rcases caseTree_dependencies 1 (vertices n) (branch n) f member with eq | eq | ⟨u,hu,member⟩
  · subst f
    exact ⟨.cases 1 (vertices n),by simp [schemas],cases_checked n 1 (by omega) (by omega)⟩
  · subst f
    exact ⟨.totality 1,by simp [schemas],totality_checked n 1 (by omega) (by omega)⟩
  · simp only [branch,DLDS.NaturalDeduction.Tree.dependencies,List.mem_eraseDups,List.mem_filter,bne_iff_ne] at member
    rcases caseTree_dependencies 2 (vertices n) (fun v => obstruction 1 u 2 v) f member.1
        with eq | eq | ⟨v,hv,hf⟩
    · subst f
      exact ⟨.cases 2 (vertices n),by simp [schemas],cases_checked n 2 (by omega) (by omega)⟩
    · subst f
      exact ⟨.totality 2,by simp [schemas],totality_checked n 2 (by omega) (by omega)⟩
    · simp only [obstruction,DLDS.NaturalDeduction.Tree.dependencies,List.mem_eraseDups,List.mem_append,
        List.mem_singleton] at hf
      rcases hf with eq | eq
      · subst f
        refine ⟨.nonedge 1 u v false,?_,obstruction_checked n u v hu hv enough⟩
        simp only [schemas,List.mem_append,List.mem_flatMap,List.mem_map]
        exact Or.inr ⟨u,hu,v,hv,rfl⟩
      · exact False.elim (member.2 eq)

theorem context_checked (n : Nat) (enough : 3 ≤ n) :
    contextCheckB (source n) (body n).dependencies (contextWitnesses n)=true :=
  context_checked_from_schemas (source n) (schemas n) _ (body_context_witnesses n enough)


theorem no_hamiltonian_cycle (n : Nat) (enough : 3 ≤ n) :
    ¬HasHamiltonianCycle (formalGraph (source n) (graph_checked n enough)) :=
  checked_body_rules_out_cycle (source n) (graph_checked n enough) (body n)
    (contextWitnesses n) (context_checked n enough) (body_formed n) (body_conclusion n)

end EmptyGraph
end DLDS.NonHamiltonicity.GraphProof
