import DLDS.Compression.Export.PastErasureDomain
import DLDS.Size.Bits.ProductionEncoding.ExportResources

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
open DLDS.Encoding.StoredPayload
namespace DLDS.Size.SharingFamily

theorem atom_injective : Function.Injective atom := by
  intro i j eq
  have names := Formula.atom.inj eq
  have lengths := congrArg String.length names
  simp only [String.length_ofList,List.length_replicate] at lengths
  omega
theorem function_injective : Function.Injective function := by
  intro i j eq
  exact atom_injective (Formula.implication.inj eq).1

def context (k : Nat) : List Formula := atom 0 :: (List.range k).map function
theorem dependencies (k : Nat) (f : Formula) :
    f ∈ (body k).dependencies ↔ f = atom 0 ∨ ∃ i < k, f = function i := by
  induction k with
  | zero => simp [body,DLDS.NaturalDeduction.Tree.dependencies]
  | succ k ih =>
      simp only [body,DLDS.NaturalDeduction.Tree.dependencies,List.mem_eraseDups,List.mem_append,List.mem_singleton,ih]
      constructor
      · rintro ((eq | prior) | prior)
        · exact Or.inr ⟨k,by omega,eq⟩
        · rcases prior with eq | ⟨i,hi,eq⟩
          · exact Or.inl eq
          · exact Or.inr ⟨i,by omega,eq⟩
        · rcases prior with eq | ⟨i,hi,eq⟩
          · exact Or.inl eq
          · exact Or.inr ⟨i,by omega,eq⟩
      · rintro (eq | ⟨i,hi,eq⟩)
        · exact Or.inl (Or.inr (Or.inl eq))
        · by_cases same : i = k
          · subst i; exact Or.inl (Or.inl eq)
          · exact Or.inl (Or.inr (Or.inr ⟨i,by omega,eq⟩))

theorem context_nodup (k : Nat) : (context k).Nodup := by
  refine List.nodup_cons.mpr ⟨?_,List.nodup_range.map function_injective⟩
  simp [function,atom]
theorem dependency_length (k : Nat) : (body k).dependencies.length = k+1 := by
  have eq : ∀ f, f ∈ (body k).dependencies ↔ f ∈ context k := by
    intro f
    rw [dependencies]
    simp only [context,List.mem_cons,List.mem_map,List.mem_range]
    constructor
    · rintro (h | ⟨i,hi,h⟩)
      · exact Or.inl h
      · exact Or.inr ⟨i,hi,h.symm⟩
    · rintro (h | ⟨i,hi,h⟩)
      · exact Or.inl h
      · exact Or.inr ⟨i,hi,h.symm⟩
  have upper := (List.Nodup.subperm (DLDS.Flow.AuthorizedGeneratorClosure.dependencies_nodup (body k)) (fun f h => (eq f).mp h)).length_le
  have lower := (List.Nodup.subperm (context_nodup k) (fun f h => (eq f).mpr h)).length_le
  have len : (context k).length = k+1 := by simp [context]
  omega

theorem tree_nodes (k : Nat) : (tree k).nodeCount + 2 = 4*2^k+k := by
  have count := closeOver_nodeCount (body k).dependencies (body k)
  rw [dependency_length] at count
  have b := nodes k
  change (tree k).nodeCount = _ at count
  omega
theorem tree_height (k : Nat) : (tree k).height = 3*k+1 := by
  change (closeOver (body k).dependencies (body k)).height = _
  rw [closeOver_height,height,dependency_length]
  omega
theorem tree_conclusion (k : Nat) : (tree k).conclusion = curry (body k).dependencies (atom k) := by
  rw [tree,closeDependencies_conclusion,conclusion]


def PremisesOpen : DLDS.NaturalDeduction.Tree → Prop
  | .hyp _ => True
  | .intro _ _ p => p.dependencies ≠ [] ∧ PremisesOpen p
  | .elim _ _ p q => p.dependencies ≠ [] ∧ q.dependencies ≠ [] ∧ PremisesOpen p ∧ PremisesOpen q

theorem body_premises (k : Nat) : PremisesOpen (body k) := by
  induction k with
  | zero => trivial
  | succ k ih =>
      refine ⟨?_,open_body k,?_,ih⟩
      · intro empty
        have present : function k ∈ (DLDS.NaturalDeduction.Tree.elim (atom k) (atom k >> atom (k+1)) (.hyp (function k)) (body k)).dependencies := by
          simp [DLDS.NaturalDeduction.Tree.dependencies]
        rw [empty] at present; contradiction
      · exact ⟨by simp [DLDS.NaturalDeduction.Tree.dependencies],open_body k,trivial,ih⟩
theorem close_premises (xs : List Formula) (t : DLDS.NaturalDeduction.Tree) (nodup : xs.Nodup)
    (subset : xs ⊆ t.dependencies) (openPremises : PremisesOpen t) : PremisesOpen (closeOver xs t) := by
  induction xs with
  | nil => exact openPremises
  | cons a xs ih =>
      have nd := List.nodup_cons.mp nodup
      refine ⟨?_,ih nd.2 (fun f h => subset (List.mem_cons_of_mem a h))⟩
      intro empty
      have present := (mem_closeOver_dependencies xs t a).mpr ⟨subset (by simp),nd.1⟩
      rw [empty] at present; contradiction

theorem encoded_nonempty (t : DLDS.NaturalDeduction.Tree) (openPremises : PremisesOpen t) (level next : Nat) :
    ∀ e ∈ (encodeNDTreeAt t level next).edges, e.DEPENDENCY ≠ [] := by
  induction t generalizing level next with
  | hyp a => simp [encodeNDTreeAt]
  | intro a b p ih =>
      intro e he
      rcases List.mem_cons.mp he with rfl | he
      · exact fun empty => openPremises.1 ((DLDS.Flow.FlowBranchingGridBridge.normalizeDep_eq_nil_iff _).mp empty)
      · exact ih openPremises.2 _ _ e he
  | elim a b p q ihp ihq =>
      intro e he
      rcases List.mem_cons.mp he with rfl | he
      · exact fun empty => openPremises.1 ((DLDS.Flow.FlowBranchingGridBridge.normalizeDep_eq_nil_iff _).mp empty)
      rcases List.mem_cons.mp he with rfl | he
      · exact fun empty => openPremises.2.1 ((DLDS.Flow.FlowBranchingGridBridge.normalizeDep_eq_nil_iff _).mp empty)
      rcases List.mem_append.mp he with hp | hq
      · exact ihp openPremises.2.2.1 _ _ e hp
      · exact ihq openPremises.2.2.2 _ _ e hq
theorem nonempty_labels (k : Nat) : DLDS.Size.AuthorizedLabelMultiplicity.NonemptyInputLabels (tree k) :=
  encoded_nonempty _ (close_premises _ _ (DLDS.Flow.AuthorizedGeneratorClosure.dependencies_nodup _) (fun _ h => h) (body_premises k)) 0 1

theorem atom_weight (k : Nat) : formulaWeight (atom k) = k+2 := by simp [formulaWeight,atom]; omega
theorem function_weight (k : Nat) : formulaWeight (function k) = 3*k+9 := by
  simp only [function,formulaWeight,atom_weight]; omega
theorem curry_weight (xs : List Formula) (f : Formula) :
    formulaWeight (curry xs f) = xs.length + (xs.map formulaWeight).sum + formulaWeight f := by
  induction xs with
  | nil => simp [curry]
  | cons a xs ih => simp only [curry,formulaWeight,ih,List.length_cons,List.map_cons,List.sum_cons]; omega
theorem conclusion_weight (k : Nat) : formulaWeight (tree k).conclusion ≤ (k+1)*(3*k+10)+k+2 := by
  rw [tree_conclusion,curry_weight,dependency_length,atom_weight]
  have bound := DLDS.Search.Circuit.sum_map_bound (body k).dependencies formulaWeight (3*k+9) (by
    intro f hf
    rcases (dependencies k f).mp hf with rfl | ⟨i,hi,rfl⟩
    · rw [atom_weight]; omega
    · rw [function_weight]; omega)
  rw [dependency_length] at bound
  nlinarith

end DLDS.Size.SharingFamily
