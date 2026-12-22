import DLDS.NonHamiltonicity.GraphFormula.Size

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.Encoding.BitCost DLDS.Encoding.StoredPayload

private def spellingFits (n : Nat) (f : Formula) : Prop :=
  formulaWeight f ≤ (2*n+7) * formulaNodes f

private theorem spelling_imp {n : Nat} {a b : Formula}
    (left : spellingFits n a) (right : spellingFits n b) : spellingFits n (a >> b) := by
  unfold spellingFits at *
  simp only [formulaWeight, formulaNodes, Nat.mul_add, Nat.mul_one]
  omega

private theorem spelling_chain (n : Nat) (fs : List Formula) (z : Formula)
    (premises : ∀ f ∈ fs, spellingFits n f) (tail : spellingFits n z) :
    spellingFits n (chain fs z) := by
  induction fs with
  | nil => exact tail
  | cons f fs ih =>
    exact spelling_imp (premises f List.mem_cons_self)
      (ih (fun g hg => premises g (List.mem_cons_of_mem _ hg)))

theorem _root_.DLDS.NonHamiltonicity.decimal_width (i n : Nat) (hi : i ≤ n+1) : i.repr.length ≤ n+2 := by
  apply (Nat.length_repr_le_iff (by omega)).mpr
  have grow (k : Nat) : k < 10^k := by
    induction k with
    | zero => decide
    | succ k ih => rw [pow_succ]; omega
  exact lt_trans (by omega : i < n+2) (grow _)

private theorem spelling_position (n i v : Nat) (hi : i ≤ n+1) (hv : v ≤ n+1) :
    spellingFits n (x canonicalNames i v) := by
  have a := _root_.DLDS.NonHamiltonicity.decimal_width i n hi
  have b := _root_.DLDS.NonHamiltonicity.decimal_width v n hv
  simp only [spellingFits, x, canonicalNames, encodeTag, formulaNodes, formulaWeight,
    String.length_append, Nat.mul_one]
  change 1 + (1 + i.repr.length + 1 + v.repr.length) ≤ _
  omega

private theorem spelling_totality (n i : Nat) (hi : i ≤ n+1) :
    spellingFits n (orx canonicalNames i) := by
  have a := _root_.DLDS.NonHamiltonicity.decimal_width i n hi
  change 1 + ("ORX" ++ toString i).length ≤ (2*n+7)*1
  rw [String.length_append, Nat.mul_one]
  change 1 + (3+i.repr.length) ≤ _
  omega

private theorem spelling_result (n : Nat) : spellingFits n (q canonicalNames) := by
  change 2 ≤ (2*n+7)*1
  omega

private theorem spelling_witness (data : SourceGraphData) (w : SchemaWitness)
    (valid : WitnessValid data w) : spellingFits data.n (checkedFormula data w) := by
  cases w with
  | totality i => exact spelling_totality _ _ (by obtain ⟨_,hi⟩ := valid; omega)
  | cases i vs =>
    obtain ⟨_,hi,perm⟩ := valid
    apply spelling_chain
    · intro f mem
      obtain ⟨v,hv,rfl⟩ := List.mem_map.mp mem
      have hv' := List.mem_range'.mp (perm.mem_iff.mp hv)
      exact spelling_imp (spelling_position _ _ _ (by omega) (by omega)) (spelling_result _)
    · exact spelling_imp (spelling_totality _ _ (by omega)) (spelling_result _)
  | repeatVertex i j v =>
    obtain ⟨_,hi,_,hj,_,hv,_⟩ := valid
    exact spelling_imp (spelling_position _ _ _ (by omega) (by omega))
      (spelling_imp (spelling_position _ _ _ (by omega) (by omega)) (spelling_result _))
  | nonedge i u v flipped =>
    obtain ⟨_,hi,_,hu,_,hv,_⟩ := valid
    cases flipped <;>
      exact spelling_imp (spelling_position _ _ _ (by omega) (by omega))
        (spelling_imp (spelling_position _ _ _ (by omega) (by omega)) (spelling_result _))
  | closingAlias v =>
    obtain ⟨_,hv⟩ := valid
    exact spelling_imp (spelling_position _ _ _ (by omega) (by omega))
      (spelling_position _ _ _ (by omega) (by omega))
  | invalid => exact False.elim valid

theorem schema_formula_weight (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) :
    formulaWeight (schemaFormula g) ≤ (2*g.n+7) * (18*g.n^3+4*g.n^2+10*g.n+1) := by
  classical
  apply le_trans (b := (2*g.n+7) * formulaNodes (schemaFormula g))
  · change spellingFits g.n (schemaFormula g)
    rw [schemaFormula_eq]
    apply spelling_chain _ _ _ _ (spelling_result _)
    intro f mem
    unfold schemaContext at mem
    obtain ⟨w, h, rfl⟩ := List.mem_map.mp mem
    exact spelling_witness _ w (of_decide_eq_true (List.mem_filter.mp h).2)
  · exact Nat.mul_le_mul_left _ (schema_formula_nodes g)

end DLDS.NonHamiltonicity
