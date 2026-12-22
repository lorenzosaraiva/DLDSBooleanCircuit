import DLDS.NonHamiltonicity.GraphFormula.Certificates
import DLDS.NonHamiltonicity.GraphFormula.Spelling
import DLDS.NonHamiltonicity.PositionalProof.Dimensions

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding DLDS.Compression.HorizontalCompressionInput DLDS.Encoding.StoredPayload
open CliqueIsolate (formulaBlock bodyCatalogue covered_formulas)

/-- A uniform spelling-weight budget for the vertex formulas of the schema proof. -/
def schemaVertexWeightBound (n : Nat) : Nat :=
  (2*n+7)*(18*n^3+4*n^2+10*n+1) + 16*(n+3)^2


private theorem position_weight (n i u : Nat) (hi : i≤n+1) (hu : u≤n+1) :
    formulaWeight (position i u) ≤ 2*n+7 := by
  have a := _root_.DLDS.NonHamiltonicity.decimal_width i n hi
  have b := _root_.DLDS.NonHamiltonicity.decimal_width u n hu
  change 1+("X" ++ toString i ++ "v" ++ toString u).length ≤ _
  simp only [String.length_append]
  change 1+(1+i.repr.length+1+u.repr.length)≤_
  omega

private theorem totality_weight (n i : Nat) (hi : i≤n+1) : formulaWeight (totality i) ≤ n+6 := by
  have a := _root_.DLDS.NonHamiltonicity.decimal_width i n hi
  change 1+("ORX" ++ toString i).length ≤ _
  rw [String.length_append]
  change 1+(3+i.repr.length)≤_
  omega

private theorem choices_weight (n i : Nat) (hi : i≤n+1) (vs : List Nat)
    (inside : ∀ v∈vs, v≤n+1) :
    formulaWeight (choices i vs) ≤ vs.length*(2*n+11)+(n+9) := by
  induction vs with
  | nil =>
    change 1+formulaWeight (totality i)+2 ≤ 0*(2*n+11)+(n+9)
    have a := totality_weight n i hi
    omega
  | cons v vs ih =>
    change 1+(1+formulaWeight (position i v)+2)+formulaWeight (choices i vs) ≤
      (vs.length+1)*(2*n+11)+(n+9)
    rw [Nat.add_mul,one_mul]
    have a := position_weight n i v hi (inside v List.mem_cons_self)
    have b := ih (fun u hu => inside u (List.mem_cons_of_mem _ hu))
    omega

private theorem catalogue_weight (n : Nat) (f : Formula) (hf : f∈bodyCatalogue n) :
    formulaWeight f ≤ 16*(n+3)^2 := by
  simp only [bodyCatalogue,List.mem_flatMap,List.mem_range] at hf
  obtain ⟨i,hi,u,hu,j,hj,v,hv,member⟩ := hf
  have a := position_weight n i u (by omega) (by omega)
  have b := position_weight n j v (by omega) (by omega)
  have c := position_weight n 1 u (by omega) (by omega)
  have e := position_weight n (n+1) u (by omega) (by omega)
  have l := totality_weight n i (by omega)
  have seq := choices_weight n i (by omega) (vertices u) (fun x hx =>
    ((vertices_member u x).mp hx).2.trans (by omega))
  rw [vertices_length] at seq
  have grow := Nat.mul_le_mul_right (2*n+11) (show u≤n+1 by omega)
  have budget : (n+1)*(2*n+11)+(n+9)+4*(2*n+7)+12 ≤ 16*(n+3)^2 := by
    nlinarith [Nat.zero_le (n^2)]
  have resultW : formulaWeight result=2 := rfl
  have imp (a b : Formula) : formulaWeight (a >> b)=1+formulaWeight a+formulaWeight b := rfl
  simp only [formulaBlock,List.mem_cons,List.not_mem_nil,or_false] at member
  rcases member with rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> (try simp only [imp,resultW]) <;> omega

private theorem prefix_weight (ctx : List Formula) (t : DLDS.NaturalDeduction.Tree) (f : Formula)
    (member : f∈DLDS.Size.SharingFamily.prefixCatalogue ctx t) :
    formulaWeight f ≤ formulaWeight (closeOver ctx t).conclusion := by
  induction ctx with
  | nil => simp [DLDS.Size.SharingFamily.prefixCatalogue] at member
  | cons a xs ih =>
    rcases List.mem_cons.mp member with rfl|below
    · exact le_rfl
    · have b := ih below
      change _≤1+formulaWeight a+formulaWeight (closeOver xs t).conclusion
      omega

theorem schema_vocabulary_weight (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) [DecidableRel g.edge]
    (noCycle : ¬ HasHamiltonianCycle g) (f : Formula)
    (hf : f∈DLDS.Compression.CoherentQuotient.vocabulary (schemaTree (adjacency g) g.n)) :
    formulaWeight f ≤ schemaVertexWeightBound g.n := by
  let ctx := schemaContext (adjacency g) g.n
  let t := body (adjacency g) g.n
  have formed := schema_tree_proof g noCycle
  have cov := body_covered (adjacency g) g.n (by have := g.atLeastThree; omega)
  have allFormulas := DLDS.Size.SharingFamily.prefix_catalogue ctx (bodyCatalogue g.n) t (covered_formulas _ cov)
  obtain ⟨v,hv,rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp hf)
  rcases List.mem_append.mp (allFormulas 0 1 v hv) with pre|core
  · have wt := prefix_weight _ _ _ pre
    change _≤formulaWeight (schemaTree (adjacency g) g.n).conclusion at wt
    rw [formed.2.2] at wt
    exact (wt.trans (schema_formula_weight g)).trans (Nat.le_add_right _ _)
  · exact (catalogue_weight _ _ core).trans (Nat.le_add_left _ _)

end DLDS.NonHamiltonicity
