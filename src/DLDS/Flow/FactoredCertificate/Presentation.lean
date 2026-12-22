import DLDS.Flow.FactoredCertificate.Consequences
import DLDS.Size.Cost.VerifySetGuard
import DLDS.Flow.Validity.TreeRows

namespace DLDS.Flow.FactoredCertificate
open DLDS.Compression.HorizontalCompressionInput Routes

def identityProof : DLDS.NaturalDeduction.Tree :=
  .intro (#"A") (#"A") (.hyp (#"A"))

/-- Repeat every block, retaining the graph and the order of its vertex keys. -/
def repeatedBlocks (f : Stored) : Stored := ⟨f.graph,f.rows.map fun (v,r) => (v,r++r)⟩

private theorem repeated_lookup (f : Stored) (v : Vertex) :
    (repeatedBlocks f).row v = f.row v ++ f.row v := by
  rcases f with ⟨g,rs⟩
  induction rs with
  | nil => rfl
  | cons e es ih =>
    rcases e with ⟨x,r⟩
    by_cases same : x = v <;> simp [Stored.row,repeatedBlocks,same] at ih ⊢ <;> assumption

private theorem repeated_routes (f : Stored) (v : Vertex) :
    Certificate.row (expand (repeatedBlocks f)) v =
      Certificate.row (expand f) v ++ Certificate.row (expand f) v := by
  simp [expand_row,repeated_lookup,expandRow]

private theorem repeated_at_production (f : Stored) (g : Graph) (v : Vertex) (slot : Nat)
    (passed : check (productions g) g f (.productionRow slot v) = true)
    (live : Certificate.row (expand f) v ≠ []) :
    check (productions g) g (repeatedBlocks f) (.productionRow slot v) = true ∧
    Positions.check (ProductionRows.kernel (productions g)) g (expand (repeatedBlocks f))
      (.productionRow slot v) = false := by
  obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ live
  constructor
  · apply (production_check_iff ..).mpr
    intro q
    rw [repeated_routes,List.mem_append,or_self]
    apply ((production_check_iff ..).mp passed q).trans
    change _ ∈ ProductionRows.step _ f.graph _ v ↔ _ ∈ ProductionRows.step _ f.graph _ v
    exact ⟨fun h => ProductionRows.step_mono _ _ _ _ (fun u r hr => by
      rw [repeated_routes]; exact List.mem_append_left _ hr) v h,
      fun h => ProductionRows.step_mono _ _ _ _ (fun u r hr => by
        rw [repeated_routes] at hr; simpa using hr) v h⟩
  · simp only [Positions.check,decide_eq_false_iff_not]
    intro eq
    have nd : (Certificate.expectedRow (ProductionRows.kernel (productions g))
        (expand (repeatedBlocks f)) v).Nodup := DLDS.Flow.Semantic.List.eraseDups_nodup' _
    rw [← eq,repeated_routes] at nd
    exact (List.nodup_append.mp nd).2.2 r hr r hr rfl

/-- At the root production position of the two-node closed identity tree, duplicating
the blocks preserves the route set and violates the ordinary list equation. -/
theorem duplicate_route_disagrees :
    let g := ndTreeToGraph identityProof
    let f := repeatedBlocks (factor (DLDS.Size.SharingFamily.graphCertificate g))
    ∃ pos ∈ Positions.positions g, check (productions g) g f pos = true ∧
      Positions.check (ProductionRows.kernel (productions g)) g (expand f) pos = false := by
  have wf : identityProof.wellFormedB = true := by
    simp [identityProof,DLDS.NaturalDeduction.Tree.wellFormedB,DLDS.NaturalDeduction.Tree.conclusion]
  have closed : identityProof.dependencies = [] := by
    simp [identityProof,DLDS.NaturalDeduction.Tree.dependencies]
  let g := ndTreeToGraph identityProof
  obtain ⟨valid,v,root,_⟩ := encoded_tree_valid identityProof wf closed
  let c := DLDS.Size.SharingFamily.graphCertificate g
  have ok := Certificate.generated_formation (ProductionRows.kernel (productions g)) g valid
  have ex := (ok.2.2 v root.1 (List.isEmpty_iff.mpr root.2)).1
  obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ ex
  have live := List.ne_nil_of_mem ((expand_factor c v r).mpr hr)
  have hv : v ∈ g.NODES.zipIdx.map Prod.fst := by simpa using root.1
  obtain ⟨⟨v',i⟩,member,same⟩ := List.mem_map.mp hv
  change v' = v at same
  subst v'
  have pos : .productionRow i v ∈ Positions.positions g := by
    unfold Positions.positions
    exact List.mem_append_left _ (List.mem_append_right _ (List.mem_map.mpr ⟨(v,i),member,rfl⟩))
  exact ⟨_,pos,repeated_at_production (factor c) g v i (complete valid _ pos) live⟩

def rootLiveRun (r : Row) := DLDS.Size.VerifyCost.anyRun
  (fun b : Block => (!b.dependencies.isEmpty && !b.paths.isEmpty,8)) r

def paddedClosedRow (n : Nat) : Row := List.replicate n ⟨[],[]⟩ ++ [⟨[[]],[[]]⟩]

theorem padded_root_cost (n : Nat) :
    rowEntries (paddedClosedRow n) = 2 ∧ rootClosed (paddedClosedRow n) = true ∧
    rootLiveRun (paddedClosedRow n) = (true,16*(n+1)) := by
  induction n with
  | zero => decide
  | succ n ih =>
    obtain ⟨a,b,c⟩ := ih
    have row : paddedClosedRow (n+1) = ⟨[],[]⟩ :: paddedClosedRow n := by
      simp [paddedClosedRow,List.replicate_succ]
    rw [row]
    constructor
    · simpa [rowEntries] using a
    constructor
    · simpa [rootClosed] using b
    · change ((rootLiveRun (paddedClosedRow n)).1,8+8+(rootLiveRun (paddedClosedRow n)).2) = _ 
      rw [c]
      simp <;> omega
theorem rootLiveRun_result (r : Row) : (rootLiveRun r).1 =
    (r.any fun b => !b.dependencies.isEmpty && !b.paths.isEmpty) :=
  DLDS.Size.VerifyCost.any_result _ _

/-- Even for a fixed graph, no function of the stored entry count bounds this
part of the root check on unrestricted block presentations. -/
theorem root_work_unbounded (budget : Nat → Nat) :
    ∃ r : Row, rowEntries r = 2 ∧ rootClosed r = true ∧ budget (rowEntries r) < (rootLiveRun r).2 := by
  let n := budget 2
  obtain ⟨h,p,c⟩ := padded_root_cost n
  refine ⟨paddedClosedRow n,h,p,?_⟩
  rw [h,c]
  change n < 16*(n+1)
  omega

end DLDS.Flow.FactoredCertificate
