import DLDS.Flow.FactoredCertificate.Cost

namespace DLDS.Flow.FactoredCertificate
open DLDS.Size.CheckerCost DLDS.Size.VerifyCost

/-- Charge one unit per block in addition to the entries in its two projections. -/
def storedSize (f : Stored) : Nat :=
  entries f + (f.rows.map fun e => e.2.length).sum

/-- An empty certificate row factors into one empty rectangle. -/
theorem empty_row_factor (v : Vertex) :
    let c : Certificate := ⟨.dlds [v] [] [], [(v, [])]⟩
    (factor c).rows = [(v, [⟨[], []⟩])] ∧
      storedSize (factor c) = 1 ∧ DLDS.Size.routeCount c = 0 := by
  exact ⟨rfl,rfl,rfl⟩

private theorem empty_keys (v : Vertex) (n : Nat) :
    mapRun (fun e : Vertex × Row => (e.1, 8)) (List.replicate n (v, [])) =
      (List.replicate n v, 16*n + 8) := by
  induction n with
  | zero => rfl
  | succ n ih => simp [List.replicate_succ,mapRun,ih,Nat.mul_succ,Nat.add_comm,Nat.add_left_comm,Nat.add_assoc]

/-- The key-order check still visits stored rows with zero blocks and zero entries. -/
theorem empty_rows_key_cost (v : Vertex) (n : Nat) :
    let g := Graph.dlds [] [] []
    let f : Stored := ⟨g, List.replicate n (v, [])⟩
    storedSize f = 0 ∧ (checkRun [] g f .rowKeyOrder).2 = 16*n + 24 := by
  dsimp only
  constructor
  · simp [storedSize,entries,rowEntries]
  · have cmp (xs : List Vertex) : (listEqRun vertexRun xs []).2 = 8 := by cases xs <;> rfl
    simp only [checkRun,empty_keys,Graph.NODES,cmp]
    omega

/-- Even an arbitrary function of stored size cannot bound this check on the fixed empty graph. -/
theorem key_cost_unbounded (v : Vertex) (budget : Nat → Nat) :
    let g := Graph.dlds [] [] []
    ∃ f : Stored, f.graph=g ∧ storedSize f=0 ∧ budget (storedSize f) < (checkRun [] g f .rowKeyOrder).2 := by
  let n := budget 0
  let f : Stored := ⟨.dlds [] [] [], List.replicate n (v, [])⟩
  obtain ⟨size,cost⟩ := empty_rows_key_cost v n
  refine ⟨f,rfl,size,?_⟩
  change budget (storedSize f) < (checkRun [] (.dlds [] [] []) f .rowKeyOrder).2
  rw [show storedSize f = 0 from size,show (checkRun [] _ f .rowKeyOrder).2 = _ from cost]
  dsimp [n]
  omega
end DLDS.Flow.FactoredCertificate
