import DLDS.Flow.Certificate.CrossCertificate.RouteBound
import DLDS.Flow.Certificate.CrossCertificate.TwoContexts


open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
open DLDS.Flow.ProductionFlow DLDS.Flow.Certificate DLDS.Size.CrossCertificate
namespace DLDS.Size.ContextCertificate

/-- Counts the largest number of distinct normalized dependency contexts among occurrences with one level and one formula. -/
def _root_.DLDS.Size.contextWidth (t : DLDS.NaturalDeduction.Tree) : Nat :=
  ((ports t).map fun p => (depth t p, (treeSpec t).formula p)).toFinset.sup
    fun a => (formulaContexts t a.1 a.2).card

theorem occurrence_width (t : DLDS.NaturalDeduction.Tree) (p : Ports t) :
    (formulaContexts t (depth t p) ((treeSpec t).formula p)).card ≤ _root_.DLDS.Size.contextWidth t := by
  unfold _root_.DLDS.Size.contextWidth
  exact Finset.le_sup (s := ((ports t).map fun q => (depth t q, (treeSpec t).formula q)).toFinset)
    (b := (depth t p, (treeSpec t).formula p)) (f := fun a : Nat × Formula => (formulaContexts t a.1 a.2).card)
    (List.mem_toFinset.mpr (List.mem_map.mpr ⟨p,ports_complete t p,rfl⟩))


noncomputable def occurrenceContext (t : DLDS.NaturalDeduction.Tree) : Vertex → Dep :=
  Function.extend (placement t 0 1) (DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.context t) (fun _ => [])

theorem occurrenceContext_at (t : DLDS.NaturalDeduction.Tree) (p : Ports t) :
    occurrenceContext t (placement t 0 1 p) = DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.context t p := by
  classical
  exact Function.Injective.extend_apply (DLDS.Flow.ProductionRows.tree_placement_injective t 0 1) _ _ p

theorem tree_context_coherent (t : DLDS.NaturalDeduction.Tree) :
    DLDS.Flow.AuthorizedDependencyCoherence.ProductionsCoherent (DLDS.Flow.ProductionRows.treeProductions t)
      (occurrenceContext t) := by
  intro e he
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp he
  have fixed := DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.fixed_context t p
  have labels := DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.input_label t p
  cases hr : (treeSpec t).rule p with
  | hyp seeds =>
    simpa [DLDS.Flow.AuthorizedDependencyCoherence.Computes,Rule.map,placement_formula,
      occurrenceContext_at,DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.fixed,hr] using fixed
  | intro a u seeds =>
    have lab := labels u (by simp [hr,Rule.inputs])
    simpa [DLDS.Flow.AuthorizedDependencyCoherence.Computes,Rule.map,Use.map,placement_formula,
      occurrenceContext_at,DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.fixed,hr,lab] using fixed
  | elim u v seeds =>
    have lu := labels u (by simp [hr,Rule.inputs])
    have lv := labels v (by simp [hr,Rule.inputs])
    simpa [DLDS.Flow.AuthorizedDependencyCoherence.Computes,Rule.map,Use.map,placement_formula,
      occurrenceContext_at,DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.fixed,hr,lu,lv] using fixed

theorem original_route_context (t : DLDS.NaturalDeduction.Tree) (n : Nat) (p : Ports t) (r : _root_.DLDS.Flow.Routes.Route)
    (hr : r ∈ DLDS.Flow.ProductionRows.evaluate
      (_root_.DLDS.Flow.ProductionRows.authorizedEntries (ndTreeToGraph t) (DLDS.Flow.ProductionRows.treeProductions t))
      (ndTreeToGraph t) n (placement t 0 1 p)) :
    r.1 = DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.context t p := by
  have coherent : DLDS.Flow.AuthorizedDependencyCoherence.ProductionsCoherent
      (_root_.DLDS.Flow.ProductionRows.authorizedEntries (ndTreeToGraph t) (DLDS.Flow.ProductionRows.treeProductions t))
      (occurrenceContext t) :=
    fun e he => tree_context_coherent t e (List.mem_filter.mp he).1
  exact (DLDS.Flow.AuthorizedDependencyCoherence.evaluate_dependencies
    (DLDS.Flow.AuthorizedDependencyCoherence.enabled_of_productionList coherent) n _ r hr).trans
      (occurrenceContext_at t p)

theorem full_row_lookup (s : DLDS.Compression.Fusion.State) (row : Vertex × List _root_.DLDS.Flow.Routes.Route)
    (hr : row ∈ (DLDS.Compression.Output.certificate s).rows) :
    row.1 ∈ s.graph.NODES ∧ row.2 = _root_.DLDS.Flow.Certificate.row (DLDS.Compression.Output.certificate s) row.1 := by
  change row ∈ _root_.DLDS.Flow.Kernel.computedRows
    (DLDS.Compression.Output.kernel s.productionList) s.graph (s.graph.NODES.length+1) at hr
  rw [_root_.DLDS.Flow.Kernel.computedRows] at hr
  obtain ⟨v,hv,rfl⟩ := List.mem_map.mp hr
  refine ⟨hv,?_⟩
  change _ = DLDS.Flow.Kernel.lookup (_root_.DLDS.Flow.Kernel.computedRows
    (DLDS.Compression.Output.kernel s.productionList) s.graph (s.graph.NODES.length+1)) v
  rw [_root_.DLDS.Flow.Kernel.computedRows,DLDS.Size.Witness.lookup_map_rows,if_pos hv]

theorem original_context_occurrence (t : DLDS.NaturalDeduction.Tree) (v : Vertex) (dep : Dep)
    (member : dep ∈ DLDS.Size.Witness.originalContexts t v) :
    ∃ p : Ports t, (placement t 0 1 p).LEVEL = v.LEVEL ∧
      (placement t 0 1 p).FORMULA = v.FORMULA ∧
      dep.toFinset = (DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.context t p).toFinset := by
  unfold DLDS.Size.Witness.originalContexts at member
  obtain ⟨row,hrow,hr⟩ := List.mem_flatMap.mp (List.mem_eraseDups.mp member)
  obtain ⟨r,routeMember,rfl⟩ := List.mem_map.mp hr
  obtain ⟨listed,same⟩ := List.mem_filter.mp hrow
  have lookup := full_row_lookup
    (_root_.DLDS.Compression.Output.exportState ⟨ndTreeToGraph t,DLDS.Flow.ProductionRows.treeProductions t⟩) row listed
  have lookup := lookup.1
  change row.1 ∈ (ndTreeToGraph t).NODES at lookup
  rw [show (ndTreeToGraph t).NODES = (ports t).map (placement t 0 1)
    from (placement_nodes t 0 1).symm] at lookup
  obtain ⟨p,hp,ep⟩ := List.mem_map.mp lookup
  refine ⟨p,?_,?_,?_⟩
  · have both : (row.1.LEVEL == v.LEVEL) = true ∧ (row.1.FORMULA == v.FORMULA) = true := by
      simpa only [Bool.and_eq_true] using same
    exact (congrArg Vertex.LEVEL ep).trans (beq_iff_eq.mp both.1)
  · have both : (row.1.LEVEL == v.LEVEL) = true ∧ (row.1.FORMULA == v.FORMULA) = true := by
      simpa only [Bool.and_eq_true] using same
    exact (congrArg Vertex.FORMULA ep).trans (beq_iff_eq.mp both.2)
  · have storedRoute := (full_row_lookup
      (_root_.DLDS.Compression.Output.exportState ⟨ndTreeToGraph t,DLDS.Flow.ProductionRows.treeProductions t⟩) row listed).2 ▸ routeMember
    have evalRoute := full_round_subset_evaluate
      (_root_.DLDS.Flow.ProductionRows.authorizedEntries (ndTreeToGraph t) (DLDS.Flow.ProductionRows.treeProductions t))
      (ndTreeToGraph t) (stdFuel (ndTreeToGraph t)) row.1 storedRoute
    rw [← ep] at evalRoute
    rw [normalize_set,original_route_context t _ p r evalRoute]

end DLDS.Size.ContextCertificate
