import DLDS.NonHamiltonicity.GraphFormula.Spelling

 

namespace DLDS.NonHamiltonicity.Covering
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity DLDS.Encoding.BitCost DLDS.Encoding.StoredPayload

/-- The usual positional case formula with a fixed vertex and varying positions. Its final premise is the already available totality atom indexed by the vertex. -/
def alternatives (atIndex : Nat → Formula) (marker : Nat) (indices : List Nat) : Formula :=
  chain (indices.map fun i => atIndex i >> result) (totality marker >> result)

def cover (n v : Nat) : Formula := alternatives (fun i => position i v) v (vertices n)

def context (edge : Nat → Nat → Bool) (n : Nat) : List Formula :=
  schemaContext edge n ++ (vertices n).map (cover n)

def goal (edge : Nat → Nat → Bool) (n : Nat) : Formula := chain (context edge n) result

noncomputable def graphGoal (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) : Formula :=
  goal (@adjacency g (fun a b => Classical.propDecidable (g.edge a b))) g.n

theorem graphGoal_eq (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) [inst : DecidableRel g.edge] :
    graphGoal g = goal (adjacency g) g.n := by
  unfold graphGoal
  rw [Subsingleton.elim (fun a b => Classical.propDecidable (g.edge a b)) inst]

theorem context_length (edge : Nat → Nat → Bool) (n : Nat) :
    (context edge n).length ≤ 3*n^3+4*n := by
  have := schema_context_length edge n
  simp only [context,List.length_append,List.length_map,vertices_length]
  omega


theorem chain_weight_append (xs ys : List Formula) (z : Formula) :
    formulaWeight (chain (xs++ys) z)+formulaWeight z =
      formulaWeight (chain xs z)+formulaWeight (chain ys z) := by
  induction xs with
  | nil => simp [chain,Nat.add_comm]
  | cons x xs ih => simp only [List.cons_append,chain,formulaWeight] at *; omega

private theorem digits (n i : Nat) (hi : i≤n+1) : i.repr.length≤n+2 := by
  apply (Nat.length_repr_le_iff (by omega)).mpr
  have growth (k : Nat) : k<10^k := by
    induction k with
    | zero => decide
    | succ k ih => rw [pow_succ]; omega
  exact lt_trans (by omega : i<n+2) (growth _)

private theorem cover_weight (n v : Nat) (hv : v∈vertices n) :
    formulaWeight (cover n v) ≤ n*(2*n+11)+(n+9) := by
  have vb := (vertices_member n v).mp hv
  have vd := digits n v (by omega)
  have marker : formulaWeight (totality v)≤n+6 := by
    change 1+("ORX"++toString v).length≤_
    rw [String.length_append]; change 1+(3+v.repr.length)≤_; omega
  have seq (is : List Nat) (listed : ∀ i∈is, i∈vertices n) :
      formulaWeight (alternatives (fun i => position i v) v is) ≤ is.length*(2*n+11)+(n+9) := by
    induction is with
    | nil => change 1+formulaWeight (totality v)+2 ≤ 0*(2*n+11)+(n+9); omega
    | cons i is ih =>
      have ib := (vertices_member n i).mp (listed i List.mem_cons_self)
      have idig := digits n i (by omega)
      have pos : formulaWeight (position i v)≤2*n+7 := by
        change 1+("X"++toString i++"v"++toString v).length≤_
        simp only [String.length_append]; change 1+(1+i.repr.length+1+v.repr.length)≤_; omega
      have tail := ih (fun x hx => listed x (List.mem_cons_of_mem _ hx))
      change 1+(1+formulaWeight (position i v)+2)+formulaWeight (alternatives _ v is) ≤
        (is.length+1)*(2*n+11)+(n+9)
      rw [Nat.add_mul,one_mul]; omega
  simpa only [cover,vertices_length] using seq (vertices n) (fun _ h => h)

def spellingBudget (n : Nat) : Nat :=
  (2*n+7)*(18*n^3+4*n^2+10*n+1)+n*(n*(2*n+11)+n+10)

theorem goal_weight (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) :
    formulaWeight (graphGoal g) ≤ spellingBudget g.n := by
  classical
  let n := g.n
  have extra (xs : List Nat) (valid : ∀v∈xs,v∈vertices n) :
      formulaWeight (chain (xs.map (cover n)) result)≤xs.length*(n*(2*n+11)+n+10)+2 := by
    induction xs with
    | nil => simp [chain,result,q,canonicalNames,encodeTag,formulaWeight]; decide
    | cons v xs ih =>
      have head := cover_weight n v (valid v List.mem_cons_self)
      have tail := ih (fun x hx => valid x (List.mem_cons_of_mem _ hx))
      change 1+formulaWeight (cover n v)+formulaWeight (chain (xs.map (cover n)) result)≤
        (xs.length+1)*(n*(2*n+11)+n+10)+2
      rw [Nat.add_mul,one_mul]; omega
  have suffix := extra (vertices n) (fun _ h => h)
  rw [vertices_length] at suffix
  have base := schema_formula_weight g
  rw [schemaFormula_eq] at base
  have sum := chain_weight_append (schemaContext (adjacency g) n) ((vertices n).map (cover n)) result
  change _+2=_ at sum
  change formulaWeight (chain (schemaContext _ n) result) ≤ _ at base
  rw [graphGoal_eq]
  change formulaWeight (chain (_ ++ _) result) ≤ (2*n+7)*(18*n^3+4*n^2+10*n+1)+_
  dsimp only [n] at *
  omega

end DLDS.NonHamiltonicity.Covering
