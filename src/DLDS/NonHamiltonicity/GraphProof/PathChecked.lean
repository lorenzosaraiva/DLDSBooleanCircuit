import DLDS.NonHamiltonicity.GraphProof.EmptyContext
import DLDS.NonHamiltonicity.GraphProof.PathContextCatalogue

 

namespace DLDS.NonHamiltonicity.GraphProof.PathGraph
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

theorem branch_context (n fuel : Nat) (preceding : List Nat) (current : Nat)
 (enough : 3≤n) (dimension : preceding.length+fuel+1=n)
 (history : IntervalHistory preceding current)
 (distinct : (preceding++[current]).Nodup)
 (bounded : ∀ v ∈ preceding++[current], Within n v)
 (f : Formula) (member : f ∈ (branch n fuel preceding current).dependencies) :
 Allowed n f ∨ Free preceding f := by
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
   have missing := closing_not_adjacent n preceding current enough (by omega) history
   change f ∈ (closing n (preceding.headD current) current).dependencies at member
   simp only [closing,obstruction,DLDS.NaturalDeduction.Tree.dependencies,List.mem_eraseDups,List.mem_filter,
     List.mem_append,List.mem_singleton,bne_iff_ne] at member
   rcases member.1 with (hf | hf) | (hf | hf)
   · exact Or.inl (hf ▸ allowed_nonedge n n current (preceding.headD current) ⟨by omega,by omega⟩ currentBound headBound missing)
   · exact False.elim (member.2 hf)
   · exact Or.inl (hf ▸ allowed_alias n (preceding.headD current) headBound)
   · exact Or.inr (hf ▸ free_head preceding current nonempty)
 | succ fuel ih =>
   change f ∈ ((caseTree (preceding.length+2) (vertices n) (fun v =>
     if v ∈ preceding++[current] then obstruction ((preceding++[current]).idxOf v+1) v (preceding.length+2) v
     else if adjacent current v then branch n fuel (preceding++[current]) v
     else obstruction (preceding.length+1) current (preceding.length+2) v)).dependencies.filter
       (fun x => x != position (preceding.length+1) current)).eraseDups at member
   have mem := List.mem_filter.mp (List.mem_eraseDups.mp member)
   have neq : f ≠ position (preceding.length+1) current := by simpa only [bne_iff_ne] using mem.2
   have finish (h : Allowed n f ∨ Free (preceding++[current]) f) : Allowed n f ∨ Free preceding f := by
     rcases h with h | h
     · exact Or.inl h
     · rcases free_append preceding current absent f h with h | h
       · exact Or.inr h
       · exact False.elim (neq h)
   rcases caseTree_dependencies _ _ _ f mem.1 with hf | hf | ⟨v,hv,hf⟩
   · exact Or.inl (hf ▸ allowed_cases n (preceding.length+2) ⟨by omega,by omega⟩)
   · exact Or.inl (hf ▸ allowed_totality n (preceding.length+2) ⟨by omega,by omega⟩)
   · have vertexBound : Within n v := (vertices_member n v).mp hv
     split_ifs at hf with prior edge
     · have index : (preceding++[current]).idxOf v < preceding.length+1 := by
         simpa only [List.length_append,List.length_singleton] using List.idxOf_lt_length_of_mem prior
       simp only [obstruction,DLDS.NaturalDeduction.Tree.dependencies,List.mem_eraseDups,List.mem_append,List.mem_singleton] at hf
       rcases hf with hf | hf
       · exact Or.inl (hf ▸ allowed_repeat n _ _ v ⟨by omega,by omega⟩
           ⟨by omega,by omega⟩ vertexBound (by omega))
       · exact finish (Or.inr ⟨v,prior,hf⟩)
     · apply finish
       apply ih (preceding++[current]) v (by simp only [List.length_append,List.length_singleton]; omega)
         (extend_history preceding current v history edge prior)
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
     · have missing : adjacent current v=false := Bool.eq_false_iff.mpr edge
       simp only [obstruction,DLDS.NaturalDeduction.Tree.dependencies,List.mem_eraseDups,List.mem_append,List.mem_singleton] at hf
       rcases hf with hf | hf
       · exact Or.inl (hf ▸ allowed_nonedge n (preceding.length+1) current v
           ⟨by omega,by omega⟩ currentBound vertexBound missing)
       · exact False.elim (neq hf)

theorem body_context (n : Nat) (enough : 3≤n) (f : Formula)
 (member : f ∈ (body n).dependencies) : Allowed n f := by
 rcases caseTree_dependencies 1 (vertices n) (branch n (n-1) []) f member with hf | hf | ⟨v,hv,hf⟩
 · exact hf ▸ allowed_cases n 1 ⟨by omega,by omega⟩
 · exact hf ▸ allowed_totality n 1 ⟨by omega,by omega⟩
 · have result := branch_context n (n-1) [] v enough (by simp; omega)
     (singleton_history v) (by simp) (by
       intro u hu
       have eq : u=v := by simpa using hu
       exact eq ▸ (vertices_member n v).mp hv) f hf
   rcases result with result | ⟨u,hu,_⟩
   · exact result
   · simp at hu

def contextWitnesses (n : Nat) : List SchemaWitness :=
 (body n).dependencies.map (witnessFrom (source n) (schemaList n))

theorem context_checked (n : Nat) (enough : 3≤n) :
 contextCheckB (source n) (body n).dependencies (contextWitnesses n)=true :=
 context_checked_from_schemas _ _ _ (body_context n enough)

theorem body_conclusion (n : Nat) : (body n).conclusion=result := caseTree_conclusion ..


theorem no_hamiltonian_cycle (n : Nat) (enough : 3≤n) :
 ¬HasHamiltonianCycle (formalGraph (source n) (source_checked n enough)) :=
 checked_body_rules_out_cycle (source n) (source_checked n enough) (body n)
   (contextWitnesses n) (context_checked n enough) (body_formed n (by omega)) (body_conclusion n)
end DLDS.NonHamiltonicity.GraphProof.PathGraph
