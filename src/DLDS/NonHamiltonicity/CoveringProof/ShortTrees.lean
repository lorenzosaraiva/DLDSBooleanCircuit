import DLDS.NonHamiltonicity.CoveringProof.Neighbours

 

namespace DLDS.NonHamiltonicity.Covering
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity DLDS.Encoding.StoredPayload DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
open PathGraph (Within)

def isolatedBody (n w : Nat) : DLDS.NaturalDeduction.Tree :=
  splitTree (fun i => position i w) w (vertices n) fun i =>
    positionSplit (nextPosition n i) n fun v => stepConflict n i w v

def isolatedTree (edge : Nat → Nat → Bool) (n w : Nat) : DLDS.NaturalDeduction.Tree :=
  closeOver (context edge n) (isolatedBody n w)

/-- If the selected vertex equals the distinguished endpoint, the tree splits on the following position and uses an obstruction or a step conflict. The other branch uses a step conflict at the preceding position. -/
def leafBranch (n w u i x : Nat) : DLDS.NaturalDeduction.Tree :=
  if x=u then positionSplit (nextPosition n i) n fun y =>
    if y=u then .elim (position (nextPosition n i) u) result
      (obstruction (precedingPosition n i) u (nextPosition n i) u) (.hyp (position (nextPosition n i) u))
    else stepConflict n i w y
  else stepConflict n (precedingPosition n i) x w

def leafBody (n w u : Nat) : DLDS.NaturalDeduction.Tree :=
  splitTree (fun i => position i w) w (vertices n) fun i =>
    positionSplit (precedingPosition n i) n (leafBranch n w u i)

def leafTree (edge : Nat → Nat → Bool) (n w u : Nat) : DLDS.NaturalDeduction.Tree :=
  closeOver (context edge n) (leafBody n w u)

theorem isolated_body_checked (edge : Nat → Nat → Bool) (n w : Nat) (hw : Within n w)
    (none : ∀v, Within n v → ¬sourceEdge (source edge n) w v) :
    Checked (context edge n) (formulaWeight (goal edge n)) (isolatedBody n w) result := by
  let s := context_supplies edge n
  apply checked_coverSplit s hw
  intro i hi iw
  have ib := (vertices_member ..).mp hi
  apply checked_positionSplit (s.under _) (next_within ib)
  intro v hv jv
  have vb := (vertices_member ..).mp hv
  exact checked_step ((s.under _).under _) ib hw vb (none v vb) (iw.under _) jv

private theorem source_symmetric (data : SourceGraphData) {x y} : sourceEdge data x y → sourceEdge data y x :=
  fun h => h.elim Or.inr Or.inl

theorem leaf_body_checked (edge : Nat → Nat → Bool) (n w u : Nat) (enough : 3≤n)
    (hw : Within n w) (hu : Within n u) (only : ∀v, Within n v → sourceEdge (source edge n) w v → v=u) :
    Checked (context edge n) (formulaWeight (goal edge n)) (leafBody n w u) result := by
  let s := context_supplies edge n
  apply checked_coverSplit s hw
  intro i hi iw
  have ib := (vertices_member ..).mp hi
  have pb := preceding_within ib
  have nb := next_within ib
  apply checked_positionSplit (s.under _) pb
  intro x hx px
  have xb := (vertices_member ..).mp hx
  unfold leafBranch
  by_cases left : x=u
  · subst x
    simp only [ite_true]
    apply checked_positionSplit ((s.under _).under _) nb
    intro y hy ny
    have yb := (vertices_member ..).mp hy
    by_cases right : y=u
    · subst y
      simp only [ite_true]
      exact checked_repeat (((s.under _).under _).under _) pb nb hu (neighbours_distinct enough ib) (px.under _) ny
    · simp only [if_neg right]
      exact checked_step (((s.under _).under _).under _) ib hw yb (fun e => right (only y yb e))
        ((iw.under _).under _) ny
  · simp only [if_neg left]
    exact checked_step ((s.under _).under _) pb xb hw (fun e => left (only x xb (source_symmetric _ e)))
      px (by rw [next_preceding ib]; exact iw.under _)

theorem position_nodes (i n : Nat) (bs : Nat → DLDS.NaturalDeduction.Tree) (L : Nat)
    (bound : ∀v∈vertices n,(bs v).nodeCount≤L) : (positionSplit i n bs).nodeCount≤3+n*(L+2) := by
  rw [position_split_eq]
  simpa only [vertices_length] using split_nodes (position i) i (vertices n) bs L bound

theorem isolated_nodes (edge : Nat → Nat → Bool) (n w : Nat) :
    (isolatedTree edge n w).nodeCount ≤ 3*n^3+9*n^2+9*n+3 := by
  have branches (i : Nat) := position_nodes (nextPosition n i) n (stepConflict n i w) 7 (fun v _ => step_nodes ..)
  have count := split_nodes (fun i => position i w) w (vertices n) _ (3+n*(7+2)) (fun i _ => branches i)
  change (isolatedBody n w).nodeCount≤_ at count
  rw [vertices_length] at count
  rw [isolatedTree,closeOver_nodeCount]
  have ctx := context_length edge n
  nlinarith

theorem leaf_nodes (edge : Nat → Nat → Bool) (n w u : Nat) (positive : 1≤n) :
    (leafTree edge n w u).nodeCount ≤ 12*n^3+5*n^2+9*n+3 := by
  have branch (i x : Nat) : (leafBranch n w u i x).nodeCount≤3+n*9 := by
    unfold leafBranch
    split
    · apply position_nodes _ _ _ 7
      intro y hy
      split
      · simp [DLDS.NaturalDeduction.Tree.nodeCount]
      · exact step_nodes ..
    · have h := step_nodes n (precedingPosition n i) x w
      omega
  have branches (i : Nat) := position_nodes (precedingPosition n i) n _ (3+n*9) (fun x _ => branch i x)
  have count := split_nodes (fun i => position i w) w (vertices n) _ (3+n*(3+n*9+2)) (fun i _ => branches i)
  change (leafBody n w u).nodeCount≤_ at count
  rw [vertices_length] at count
  rw [leafTree,closeOver_nodeCount]
  have ctx := context_length edge n
  nlinarith

structure ClosedProof (t : DLDS.NaturalDeduction.Tree) (f : Formula) : Prop where
  formed : t.wellFormedB=true
  closed : t.dependencies=[]
  conclusion : t.conclusion=f

theorem close_checked {edge n t} (h : Checked (context edge n) (formulaWeight (goal edge n)) t result) :
    ClosedProof (closeOver (context edge n) t) (goal edge n) ∧
      weightsFit (formulaWeight (goal edge n)) (closeOver (context edge n) t) := by
  refine ⟨⟨closeOver_wellFormed _ _ h.formed,?_,?_⟩,?_⟩
  · apply List.eq_nil_iff_forall_not_mem.mpr
    intro f mem
    obtain ⟨free,missing⟩ := (mem_closeOver_dependencies _ _ f).mp mem
    exact missing (h.uses f free)
  · rw [closeOver_conclusion,curry_eq_chain,h.conclusion,goal]
  · exact fit_close _ _ _ h.weights (by rw [h.conclusion]; exact le_rfl)

/-- The covering tree associated with a listed isolated vertex is a closed proof with the stated dimensions. -/
theorem isolated_proof (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) (w : Nat)
    (hw : Within g.n w) (isolated : ∀ v, Within g.n v → ¬g.edge w v) :
    letI : DecidableRel g.edge := fun a b => Classical.propDecidable (g.edge a b)
    let t := isolatedTree (adjacency g) g.n w
    ClosedProof t (graphGoal g) ∧ t.nodeCount ≤ 3*g.n^3+9*g.n^2+9*g.n+3 := by
  classical
  rw [graphGoal_eq]
  exact ⟨(close_checked (isolated_body_checked _ _ _ hw (fun v hv e => isolated v hv ((data_edge g w v hw hv).mp e)))).1,
    isolated_nodes _ _ _⟩

/-- Gives the proof-tree properties and bounds for the covering construction at a vertex with the specified unique neighbour. -/
theorem leaf_proof (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) (w u : Nat)
    (hw : Within g.n w) (hu : Within g.n u) (_adjacent : g.edge w u)
    (only : ∀v, Within g.n v → g.edge w v → v=u) :
    letI : DecidableRel g.edge := fun a b => Classical.propDecidable (g.edge a b)
    let t := leafTree (adjacency g) g.n w u
    ClosedProof t (graphGoal g) ∧ t.nodeCount ≤ 12*g.n^3+5*g.n^2+9*g.n+3 := by
  classical
  rw [graphGoal_eq]
  exact ⟨(close_checked (leaf_body_checked _ _ _ _ g.atLeastThree hw hu
    (fun v hv e => only v hv ((data_edge g w v hw hv).mp e)))).1,leaf_nodes _ _ _ _ (by have := g.atLeastThree; omega)⟩

end DLDS.NonHamiltonicity.Covering
