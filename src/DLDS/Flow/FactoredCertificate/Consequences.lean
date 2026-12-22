import DLDS.Flow.FactoredCertificate.Checks

namespace DLDS.Flow.FactoredCertificate
open Routes DLDS.Compression.HorizontalCompressionInput
open DLDS.Search.AuthorizedPositions (Position)

def Passes (xs : ProductionRows.ProductionEntries) (g : Graph) (f : Stored) : Prop :=
  ∀ pos ∈ Positions.positions g, check xs g f pos = true

private theorem passes_iff (xs : ProductionRows.ProductionEntries) (g : Graph) (f : Stored) :
    Passes xs g f ↔ Certificate.Formed g (expand f) ∧ WellFormed g ∧
    (∀ v ∈ g.NODES, ∀ q, q ∈ Certificate.row (expand f) v ↔
      q ∈ Certificate.expectedRow (ProductionRows.kernel xs) (expand f) v) ∧
    Certificate.RootsClosed g (expand f) := by
  unfold Passes Positions.positions
  simp only [List.forall_mem_append,List.forall_mem_cons,List.forall_mem_nil,List.forall_mem_map,
    List.mem_filter,and_imp,production_check_iff,check,decide_eq_true_eq,forall_const,and_true]
  simp only [List.not_mem_nil,false_implies,forall_const,and_true]
  rw [Positions.forall_zipIdx_fst_iff g.NODES (fun v => equalRoutes (f.row v) (producedRow xs f.graph f.row v) = true)]
  rw [Positions.forall_zipIdx_fst_iff g.NODES (fun v => (Graph.neighborhood.outgoing v g).isEmpty = true →
    rootClosed (f.row v) = true)]
  have equations (v : Vertex) : equalRoutes (f.row v) (producedRow xs f.graph f.row v) = true ↔
      ∀ q, q ∈ Certificate.row (expand f) v ↔ q ∈ Certificate.expectedRow (ProductionRows.kernel xs) (expand f) v :=
    production_check_iff xs g f 0 v
  simp only [equations,rootClosed_iff,Certificate.Formed,Certificate.RootsClosed,expand_row,WellFormed]
  simp only [expand, List.map_map,Function.comp_def]
  tauto

theorem sound {g : Graph} {f : Stored} (pass : Passes (productions g) g f)
    {v : Vertex} (root : RootAt g v) : DLDS.NaturalDeduction.Derives [] v.FORMULA := by
  obtain ⟨formed,domain,equations,roots⟩ := (passes_iff ..).mp pass
  apply DLDS.Size.Witness.checked_root_derives (productions g) g (expand f) _ v root.1
    (List.isEmpty_iff.mpr root.2)
  apply (DLDS.Size.Witness.check_iff ..).mpr
  refine ⟨formed,domain,?_,roots⟩
  intro v hv q hq
  have := (equations v hv q).mp hq
  simpa [Certificate.expectedRow,ProductionRows.kernel,formed.1] using this

theorem complete {g : Graph} (valid : Valid g) :
    Passes (productions g) g (factor (DLDS.Size.SharingFamily.graphCertificate g)) := by
  let xs := productions g
  let c := DLDS.Size.SharingFamily.graphCertificate g
  have ok := Certificate.generated_formation (ProductionRows.kernel xs) g valid
  change Certificate.Accepted _ g c at ok
  apply (passes_iff ..).mpr
  refine ⟨?_,ok.2.1.1.1,?_,?_⟩
  · simpa [Certificate.Formed,expand,factor,List.map_map,Function.comp_def] using ok.1
  · intro v hv q
    rw [expand_factor]
    have eq := ok.2.1.2 v hv
    change Certificate.row c v = ProductionRows.step xs g (Certificate.row c) v at eq
    change _ ↔ q ∈ ProductionRows.step xs g (Certificate.row (expand (factor c))) v
    rw [eq]
    exact ⟨fun h => ProductionRows.step_mono xs g _ _ (fun u r hr => (expand_factor c u r).mpr hr) v h,
      fun h => ProductionRows.step_mono xs g _ _ (fun u r hr => (expand_factor c u r).mp hr) v h⟩
  · intro v hv ht
    have h := ok.2.2 v hv ht
    obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ h.1
    exact ⟨List.ne_nil_of_mem ((expand_factor c v r).mpr hr),fun q hq => h.2 q ((expand_factor c v q).mp hq)⟩

theorem compression (t : DLDS.NaturalDeduction.Tree) (formed : t.wellFormedB = true)
    (closed : t.dependencies = []) :
    let g := DLDS.Compression.compress t
    Passes (productions g) g (factor (DLDS.Size.SharingFamily.graphCertificate g)) ∧
      ∃ v, RootAt g v ∧ v.FORMULA = t.conclusion := by
  obtain ⟨valid,root⟩ := DLDS.Compression.compress_valid t formed closed
  exact ⟨complete valid,root⟩

end DLDS.Flow.FactoredCertificate
