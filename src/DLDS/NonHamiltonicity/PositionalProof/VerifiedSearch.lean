import DLDS.NonHamiltonicity.GraphProof.EmptyContext
import DLDS.NonHamiltonicity.PositionalProof.ClosingCycle
import DLDS.NonHamiltonicity.PositionalProof.OrderedGraph
import DLDS.NonHamiltonicity.PositionalProof.PositionalTree

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

open PathGraph (Within Free free_append free_head closing schemaList)
variable (relation : Nat → Nat → Bool)

theorem branch_context (n fuel : Nat) (preceding : List Nat) (current : Nat)
 (enough : 3≤n) (dimension : preceding.length+fuel+1=n)
 (noCycle : ¬HasHamiltonianCycle (formalGraph (source relation n) (source_checked relation n enough)))
 (history : (preceding++[current]).IsChain (sourceEdge (source relation n)))
 (distinct : (preceding++[current]).Nodup)
 (bounded : ∀ v ∈ preceding++[current], Within n v)
 (f : Formula) (member : f ∈ (branch (graphEdge relation n) n fuel preceding current).dependencies) :
 Allowed relation n f ∨ Free preceding f := by
 have currentBound : Within n current := bounded current (by simp)
 have absent : current ∉ preceding := by
   have pairwise := (List.nodup_append.mp distinct).2.2
   intro hc
   exact pairwise current hc current (by simp) rfl
 induction fuel generalizing preceding current with
 | zero =>
   have nonempty : preceding≠[] := by intro eq; subst preceding; simp at dimension; omega
   have headBound : Within n (preceding.headD current) := by
     apply bounded
     cases preceding with
     | nil => contradiction
     | cons a rest => simp
   have missing : graphEdge relation n current (preceding.headD current)=false := by
     apply Bool.eq_false_iff.mpr
     intro edge
     apply noCycle
     apply cycle_of_order _ (preceding++[current]) (by change (preceding++[current]).length=n; simp; omega) distinct bounded history
     change sourceEdge (source relation n) _ _
     have found := (source_edge relation n _ _).mpr edge
     rw [List.getLastD_eq_getLast?,List.getLast?_concat]
     cases preceding with
     | nil => contradiction
     | cons a l => exact found
   change f ∈ (closing n (preceding.headD current) current).dependencies at member
   simp only [closing,obstruction,DLDS.NaturalDeduction.Tree.dependencies,List.mem_eraseDups,List.mem_filter,
     List.mem_append,List.mem_singleton,bne_iff_ne] at member
   rcases member.1 with (hf | hf) | (hf | hf)
   · exact Or.inl (hf ▸ allowed_nonedge relation n n current (preceding.headD current) ⟨by omega,by omega⟩ currentBound headBound missing)
   · exact False.elim (member.2 hf)
   · exact Or.inl (hf ▸ allowed_alias relation n (preceding.headD current) headBound)
   · exact Or.inr (hf ▸ free_head preceding current nonempty)
 | succ fuel ih =>
   change f ∈ ((caseTree (preceding.length+2) (vertices n) (fun v =>
     if v ∈ preceding++[current] then obstruction ((preceding++[current]).idxOf v+1) v (preceding.length+2) v
     else if graphEdge relation n current v then branch (graphEdge relation n) n fuel (preceding++[current]) v
     else obstruction (preceding.length+1) current (preceding.length+2) v)).dependencies.filter
       (fun x => x != position (preceding.length+1) current)).eraseDups at member
   have mem := List.mem_filter.mp (List.mem_eraseDups.mp member)
   have neq : f ≠ position (preceding.length+1) current := by simpa only [bne_iff_ne] using mem.2
   have finish (h : Allowed relation n f ∨ Free (preceding++[current]) f) : Allowed relation n f ∨ Free preceding f := by
     rcases h with h | h
     · exact Or.inl h
     · rcases free_append preceding current absent f h with h | h
       · exact Or.inr h
       · exact False.elim (neq h)
   rcases caseTree_dependencies _ _ _ f mem.1 with hf | hf | ⟨v,hv,hf⟩
   · exact Or.inl (hf ▸ allowed_cases relation n (preceding.length+2) ⟨by omega,by omega⟩)
   · exact Or.inl (hf ▸ allowed_totality relation n (preceding.length+2) ⟨by omega,by omega⟩)
   · have vertexBound : Within n v := (vertices_member n v).mp hv
     split_ifs at hf with prior edge
     · have index : (preceding++[current]).idxOf v < preceding.length+1 := by
         simpa only [List.length_append,List.length_singleton] using List.idxOf_lt_length_of_mem prior
       simp only [obstruction,DLDS.NaturalDeduction.Tree.dependencies,List.mem_eraseDups,List.mem_append,List.mem_singleton] at hf
       rcases hf with hf | hf
       · exact Or.inl (hf ▸ allowed_repeat relation n _ _ v ⟨by omega,by omega⟩
           ⟨by omega,by omega⟩ vertexBound (by omega))
       · exact finish (Or.inr ⟨v,prior,hf⟩)
     · apply finish
       apply ih (preceding++[current]) v (by simp only [List.length_append,List.length_singleton]; omega)
         (by
           rw [List.append_assoc]
           apply List.isChain_append_cons_cons.mpr
           exact ⟨history,(source_edge relation n _ _).mpr edge,by simp⟩)
       · simpa only [List.nodup_append,List.nodup_singleton,true_and,and_true] using
           And.intro distinct (by intro a ha b hb; have eq := List.mem_singleton.mp hb; subst b; exact fun eq => prior (eq ▸ ha))
       · intro a ha
         rcases List.mem_append.mp ha with ha | ha
         · exact bounded a ha
         · have eq := List.mem_singleton.mp ha
           exact eq ▸ vertexBound
       · exact hf
       · exact vertexBound
       · exact prior
     · have missing : graphEdge relation n current v=false := Bool.eq_false_iff.mpr edge
       simp only [obstruction,DLDS.NaturalDeduction.Tree.dependencies,List.mem_eraseDups,List.mem_append,List.mem_singleton] at hf
       rcases hf with hf | hf
       · exact Or.inl (hf ▸ allowed_nonedge relation n (preceding.length+1) current v
           ⟨by omega,by omega⟩ currentBound vertexBound missing)
       · exact False.elim (neq hf)

theorem body_context (n : Nat) (enough : 3≤n)
 (noCycle : ¬HasHamiltonianCycle (formalGraph (source relation n) (source_checked relation n enough))) (f : Formula)
 (member : f ∈ (body (graphEdge relation n) n).dependencies) : Allowed relation n f := by
 rcases caseTree_dependencies 1 (vertices n) (branch (graphEdge relation n) n (n-1) []) f member with hf | hf | ⟨v,hv,hf⟩
 · exact hf ▸ allowed_cases relation n 1 ⟨by omega,by omega⟩
 · exact hf ▸ allowed_totality relation n 1 ⟨by omega,by omega⟩
 · have result := branch_context relation n (n-1) [] v enough (by simp; omega)
     noCycle (by simp) (by simp) (by
       intro u hu
       have eq : u=v := by simpa using hu
       exact eq ▸ (vertices_member n v).mp hv) f hf
   rcases result with result | ⟨u,hu,_⟩
   · exact result
   · simp at hu

def contextWitnesses (n : Nat) : List SchemaWitness :=
 (body (graphEdge relation n) n).dependencies.map (witnessFrom (source relation n) (schemaList n))

theorem context_checked (n : Nat) (enough : 3≤n)
 (noCycle : ¬HasHamiltonianCycle (formalGraph (source relation n) (source_checked relation n enough))) :
 contextCheckB (source relation n) (body (graphEdge relation n) n).dependencies (contextWitnesses relation n)=true :=
 context_checked_from_schemas _ _ _ (body_context relation n enough noCycle)

theorem body_conclusion (n : Nat) : (body (graphEdge relation n) n).conclusion=result := caseTree_conclusion ..

theorem tree_conclusion (n : Nat) :
 (tree (graphEdge relation n) n).conclusion=DLDS.NonHamiltonicity.HamiltonianContext.Positional.chain (body (graphEdge relation n) n).dependencies (q canonicalNames) := by
 rw [tree,closeDependencies_conclusion,curry_eq_chain,body_conclusion]
 rfl


theorem checked_iff_no_cycle (n : Nat) (enough : 3 ≤ n) :
    contextCheckB (source relation n) (body (graphEdge relation n) n).dependencies
      (contextWitnesses relation n)=true ↔
      ¬HasHamiltonianCycle (formalGraph (source relation n) (source_checked relation n enough)) := by
  constructor
  · intro checked
    exact checked_body_rules_out_cycle _ (source_checked relation n enough) _ _ checked
      (body_formed _ n (by omega)) (body_conclusion relation n)
  · exact context_checked relation n enough

theorem generated_derivation (n : Nat) (enough : 3 ≤ n)
    (noCycle : ¬HasHamiltonianCycle (formalGraph (source relation n) (source_checked relation n enough))) :
    let data := source relation n
    let b := body (graphEdge relation n) n
    let t := tree (graphEdge relation n) n
    t.wellFormedB=true ∧ t.dependencies=[] ∧ t.conclusion=chain b.dependencies (q canonicalNames) ∧
    graphCheckB data=true ∧ contextCheckB data b.dependencies (contextWitnesses relation n)=true ∧
    DLDS.NaturalDeduction.Derives [] (chain b.dependencies (q canonicalNames)) :=
  ⟨tree_formed _ _ (by omega),tree_closed _ _,tree_conclusion relation n,source_checked relation n enough,
    context_checked relation n enough noCycle,extracted_certificate_sound (tree_formed _ _ (by omega))
      (tree_conclusion relation n) (tree_closed _ _)⟩
end DLDS.NonHamiltonicity
