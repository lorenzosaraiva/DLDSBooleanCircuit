import DLDS.Compression.SharingPaths.ProductionShapes
import DLDS.Flow.Certificate.Package.GraphBounds
 

namespace DLDS.Size.SharingFamily
open DLDS DLDS.Flow DLDS.Flow.Routes DLDS.Flow.ProductionRows DLDS.Flow.ProductionFlow
open DLDS.Compression DLDS.Compression.SharingDependencyCoherence
open DLDS.Flow.AuthorizedDependencyCoherence
open DLDS.Compression.SharingFamily.Prefix
open DLDS.Size.SharingPaths
open DLDS.Encoding.BitCost

private theorem compact_incidence (k : Nat) : FormulaIncidence (DLDS.Compression.SharingFamily.initial k).graph (Compact.package k).graph := by
  have raw := completed_formula_incidence k
  constructor
  · intro v hv mark
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hv
    exact raw.1 x hx mark
  · intro e he
    obtain ⟨f,hf,rfl⟩ := List.mem_map.mp he
    exact raw.2 f hf

private theorem compact_coherent (k : Nat) :
    ProductionsCoherent (productions (Compact.package k).graph) (Γ k) :=
  full_coherent_of_incidence k _ (compact_incidence k) (Compact.hc_valid k).2.1

theorem compact_valid (k : Nat) : Valid (Compact.package k).graph := by
  let d := (Output.execute k).state.graph
  let g := (Compact.package k).graph
  have frame := Output.execute_frame k
  apply (valid_iff_full_roots_closed (Compact.hc_valid k)).mpr
  intro x hx terminal r member
  obtain ⟨v,hv,rfl⟩ := List.mem_map.mp hx
  change (Graph.neighborhood.outgoing (PastErasure.vertex v) (PastErasure.graph d)).isEmpty=true at terminal
  rw [PastErasure.outgoing d (Compact.hc_unique k) (Compact.hc_supported k) v hv,List.isEmpty_map] at terminal
  obtain rfl := frame.terminal v hv (List.isEmpty_iff.mp terminal)
  have zero : (PastErasure.vertex (originalRoot k)).LEVEL=0 := root_level k
  have ctx := evaluate_dependencies (enabled_of_productionList (compact_coherent k)) _ _ _ member
  have fit : WordFit g := by
    intro a ha
    obtain ⟨b,hb,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp ha)
    exact Ancestry.realized_fit frame.levels frame.realized b hb
  have words : WordFrame (productions g) := by
    intro v q h seed hs
    exact selected_seed_fit fit ⟨h,productions_authorized _ _ _ h⟩ seed hs
  exact ⟨ctx.trans (Fan.zero_assignment k _ zero),level_zero_exhausts _ _ (Compact.hc_valid k).2.1 words _ zero _ _ member⟩

/-- The complete certificate generated with the graph's full production list. -/
def graphCertificate (g : Graph) := Certificate.generateFor (ProductionRows.kernel (productions g)) g

private theorem graph_certificate_rows (g : Graph) (valid : Valid g) :
    (graphCertificate g).rows=g.NODES.map (fun v=>(v,ProductionRows.evaluate (productions g) g (stdFuel g) v)) := by
  change Kernel.memoAt (ProductionRows.kernel (productions g)) g _=_
  rw [kernel_memo_eq_spec _ _ valid.1]
  rfl

private theorem coherent_routes (g : Graph) (valid : Valid g) {assignment : Vertex→Dep}
    (ctx : ProductionsCoherent (productions g) assignment) :
    routeCount (graphCertificate g)≤g.NODES.length*(1+FlowSize.wordTotal g) := by
  unfold routeCount
  rw [graph_certificate_rows g valid]
  simp only [List.map_map,Function.comp_def]
  apply DLDS.Search.Circuit.sum_map_bound
  intro v _
  rw [AuthorizedRouteBounds.raw_length_eq_distinct]
  simpa only [one_mul] using AuthorizedRouteBounds.distinct_word_bound (productions g) g (stdFuel g) v 1 (by
    intro word
    apply Finset.card_le_one.mpr
    intro a ha b hb
    obtain ⟨ha,ea⟩ := Finset.mem_filter.mp ha
    obtain ⟨hb,eb⟩ := Finset.mem_filter.mp hb
    have dep := evaluate_dependencies (enabled_of_productionList (d := g) ctx) (stdFuel g) v
    exact Prod.ext ((dep a (List.mem_toFinset.mp ha)).trans (dep b (List.mem_toFinset.mp hb)).symm) (ea.trans eb.symm))

theorem _root_.DLDS.Size.SharingFamily.strict_checks {g : Graph} (valid : Valid g) :
    ∀ pos∈Positions.positions g,Positions.check (ProductionRows.kernel (productions g)) g (graphCertificate g) pos=true := by
  exact (Positions.positions_pass_iff ..).mpr (Certificate.generated_formation _ _ valid)


open DLDS.Size.CompactProof

def graphCertificateBound (k : Nat) : Nat :=
  let V := _root_.DLDS.Flow.Compact.nodeBudget k
  let W := _root_.DLDS.Size.SharingChain.sparseAncestryBound k*(3*k+1)
  let F := 68*CoherentQuotient.familyF k
  let G := PackageBounds.bitBound k
  2*G + (1+V*(2+(G+1+_root_.DLDS.Size.SharingChain.sparseRouteBound k*(2+(dependencyBits V F+residualBits V W)))))

private theorem compact_certificate_bits (k : Nat)
    (residualBound : ∀ w, FlowSize.ResidualAllowed (Compact.package k).graph w →
      Cost.list Cost.numeral w ≤ residualBits (Compact.package k).graph.NODES.length
        (FlowSize.wordTotal (Compact.package k).graph)) :
    let g := (Compact.package k).graph
    graphCertificateBits g (graphCertificate g)≤graphCertificateBound k := by
  let g := (Compact.package k).graph
  let c := graphCertificate g
  let t := tree k
  have valid := compact_valid k
  have nodes : g.NODES.length ≤ _root_.DLDS.Flow.Compact.nodeBudget k := Compact.nodes k
  have words : FlowSize.wordTotal g≤_root_.DLDS.Size.SharingChain.sparseAncestryBound k*(3*k+1) :=
    (Compact.word_total k).trans (Nat.mul_le_mul_right _ (PackageBounds.compact_paths k))
  have formulas : largestFormula g ≤ 68*CoherentQuotient.familyF k :=
    Finset.sup_le (fun v hv => Compact.formula_bits k v (List.mem_toFinset.mp hv))
  have bits := PackageBounds.compact_bits k
  change (DLDS.Encoding.BitCost.package.encode _).length≤_ at bits
  rw [package_length] at bits
  have gb : Cost.graph g≤PackageBounds.bitBound k := (Nat.le_add_right .. |>.trans (Nat.le_add_right ..)).trans bits
  have total : routeCount c≤_root_.DLDS.Size.SharingChain.sparseRouteBound k :=
    (coherent_routes g valid (compact_coherent k)).trans (Nat.mul_le_mul nodes (Nat.add_le_add_left words 1))
  have rows : c.rows=_ := graph_certificate_rows g valid
  let B := dependencyBits (_root_.DLDS.Flow.Compact.nodeBudget k) (68*CoherentQuotient.familyF k)+residualBits (_root_.DLDS.Flow.Compact.nodeBudget k) (_root_.DLDS.Size.SharingChain.sparseAncestryBound k*(3*k+1))
  have row (z : Vertex × List Route) (hz : z∈c.rows) :
      Cost.row z≤PackageBounds.bitBound k+1+_root_.DLDS.Size.SharingChain.sparseRouteBound k*(2+B) := by
    have count : z.2.length≤_root_.DLDS.Size.SharingChain.sparseRouteBound k := (length_charge (List.mem_map.mpr ⟨z,hz,rfl⟩)).trans total
    rw [rows] at hz
    obtain ⟨v,hv,rfl⟩ := List.mem_map.mp hz
    have vb := VerifyCost.member_cost Cost.vertex g.NODES v hv
    have vertex : Cost.vertex v≤PackageBounds.bitBound k := by unfold Cost.graph at gb;omega
    let rs := ProductionRows.evaluate (productions g) g (stdFuel g) v
    have values (r : Route) (h : r∈rs) : Cost.route r≤B := by
      obtain ⟨canon,scope,word⟩ := route_fields _ _ valid.1 _ _ hv _ h
      have dep := dependency_field_bits g _ canon.1 scope
      have residual := residualBound _ word
      change Cost.list Cost.formula r.1+Cost.list Cost.numeral r.2≤_
      apply (Nat.add_le_add dep residual).trans
      dsimp only [B,dependencyBits,residualBits,identifierBits]
      gcongr
    have rowBits := Compact.list_bits_bound rs Cost.route B values
    have cap := rowBits.trans (Nat.add_le_add_left (Nat.mul_le_mul_right (2+B) count) 1)
    change Cost.vertex v+Cost.list Cost.route rs≤_
    omega
  have bound := Compact.list_bits_bound c.rows Cost.row _ row
  have len : c.rows.length=g.NODES.length := by rw [rows,List.length_map]
  rw [len] at bound
  have final := bound.trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ nodes) 1)
  change graphCertificateBits g c≤_
  rw [graphCertificateBits,graph_length,certificate_length]
  change Cost.graph g + (Cost.graph g + Cost.list Cost.row c.rows)≤_
  dsimp only [graphCertificateBound]
  dsimp only [B] at final
  omega


end DLDS.Size.SharingFamily
