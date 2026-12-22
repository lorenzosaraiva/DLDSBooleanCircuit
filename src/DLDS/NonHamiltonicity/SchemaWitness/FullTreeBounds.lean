import DLDS.NonHamiltonicity.SchemaWitness.GraphCertificates
import DLDS.Flow.Certificate.Package.CertificateRoutes

 

set_option maxHeartbeats 8000000
namespace DLDS.NonHamiltonicity
open DLDS.Flow DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness
open DLDS.Flow.FlowBranchingGridBridge DLDS.Compression.HorizontalCompressionInput
open DLDS.Flow.ProductionFlow
open private selected_typed from DLDS.Flow.Validity.TreeGraphValidity
open private every_encoded_node from DLDS.NonHamiltonicity.SchemaWitness.Rows

private theorem tree_edge_sources (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true) (v : Vertex)
    (listed : v ∈ (ndTreeToGraph t).NODES) :
    let d := ndTreeToGraph t
    let es := Graph.neighborhood.incoming v d
    es.length ≤ 2 ∧ ∀ e ∈ es, ∃ (u : DLDS.NaturalDeduction.Tree) (l k : Nat),
      e.START = (encodeNDTreeAt u l k).root ∧ e.DEPENDENCY = normalizeDep u.dependencies ∧
      ∀ x ∈ (encodeNDTreeAt u l k).nodes, Graph.neighborhood.incoming x d = Graph.neighborhood.incoming x (encodedGraphAt u l k) := by
  let d := ndTreeToGraph t
  revert listed
  apply every_encoded_node t 0 1 d wf (t.height+1) (by omega) (fun _ h => h) (fun _ _ => rfl)
  intro s l k _ _ _ inc
  dsimp only
  rw [inc _ (encodeNDTreeAt_root_mem_nodes ..)]
  cases s with
  | hyp a =>
    change ([] : List Deduction).length ≤ 2 ∧ _
    exact ⟨by decide,fun _ h => False.elim (List.not_mem_nil h)⟩
  | intro a b u =>
    unfold encodedGraphAt
    rw [encodeNDTreeAt_intro_root_incoming]
    refine ⟨by simp,?_⟩
    intro e he
    obtain rfl := List.mem_singleton.mp he
    exact ⟨u,_,_,rfl,rfl,fun x hx => (inc x (List.mem_cons_of_mem _ hx)).trans (encodeNDTreeAt_intro_child_incoming a b u l k hx)⟩
  | elim a b u z =>
    unfold encodedGraphAt
    rw [encodeNDTreeAt_elim_root_incoming]
    refine ⟨by simp,?_⟩
    intro e he
    rcases List.mem_cons.mp he with rfl | he
    · exact ⟨u,_,_,rfl,rfl,fun x hx => (inc x (List.mem_cons_of_mem _ (List.mem_append_left _ hx))).trans
        (encodeNDTreeAt_elim_major_incoming a b u z l k hx)⟩
    · obtain rfl := List.mem_singleton.mp he
      exact ⟨z,_,_,rfl,rfl,fun x hx => (inc x (List.mem_cons_of_mem _ (List.mem_append_right _ hx))).trans
        (encodeNDTreeAt_elim_minor_incoming a b u z l k hx)⟩

private theorem crossing_dependencies (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true)
    (tb : _root_.DLDS.Flow.ProductionList) (n : Nat) {v : Vertex} (hv : v ∈ (ndTreeToGraph t).NODES)
    {u : Use Vertex} (edge : u.edge id v ∈ Graph.neighborhood.incoming v (ndTreeToGraph t)) {r : Route}
    (mem : r ∈ _root_.DLDS.Compression.Output.evaluate tb (ndTreeToGraph t) n u.port) {tail} (ok : cross u r = some tail) :
    r.1 = u.label := by
  obtain ⟨s,l,k,loc,dep,inc⟩ := (tree_edge_sources t wf v hv).2 _ edge
  change u.port = _ at loc
  change u.label = _ at dep
  have canon := (ProductionRows.evaluate_basis_represented tb _ n u.port r mem).1
  have sub := encoded_route_dependencies tb _ s l k n inc r (loc ▸ mem)
  by_cases h : u.label = []
  · rw [h] at dep ⊢
    rw [←dep] at sub
    exact List.eq_nil_iff_forall_not_mem.mpr (fun x hx => List.not_mem_nil (sub hx))
  · have eq : depSetEq r.1 u.label = true := by
      unfold cross at ok
      split at ok
      · rename_i hit
        simpa [List.isEmpty_iff,h] using hit
      · contradiction
    exact canonicalDep_eq_of_depSetEq canon (dep ▸ normalizeDep_canonical _) eq

private def dischargeAt : Formula → Formula
  | .implication a _ => a
  | f => f

private def localEdgeRoutes (v : Vertex) (es : List Deduction) : List Route :=
  (normalizeDep [v.FORMULA],[]) ::
    (es.map (fun e => (depRemove e.DEPENDENCY (dischargeAt v.FORMULA),[])) ++
      es.flatMap (fun major => es.map (fun minor => (mergeDependencies minor.DEPENDENCY major.DEPENDENCY,[]))))

private theorem authorized_edge {tb : _root_.DLDS.Flow.ProductionList} {d : Graph} {v : Vertex} {p : ProductionRows.Production}
    (sel : ProductionRows.Selected tb d v p) {u : Use Vertex} (h : u ∈ p.inputs) :
    u.edge id v ∈ Graph.neighborhood.incoming v d := by
  have a := sel.2
  simp only [ProductionRows.authorizedB,Bool.and_eq_true] at a
  exact of_decide_eq_true (List.all_eq_true.mp a.1.2 u h)

/-- Every complete row of an encoded well-formed tree has at most seven routes: one source, two unary choices and four ordered binary choices. -/
theorem full_tree_row_length (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true) (v : Vertex)
    (hv : v ∈ (ndTreeToGraph t).NODES) (n : Nat) :
    (_root_.DLDS.Compression.Output.evaluate (productions (ndTreeToGraph t)) (ndTreeToGraph t) n v).length ≤ 7 := by
  let d := ndTreeToGraph t
  let tb := productions d
  let es := Graph.neighborhood.incoming v d
  have inputs := (tree_edge_sources t wf v hv).1
  change es.length ≤ 2 at inputs
  have sub : _root_.DLDS.Compression.Output.evaluate tb d n v ⊆ localEdgeRoutes v es := by
    intro r hr
    have word := (ProductionRows.evaluate_basis_represented tb d n v r hr).2.2
    change r.2 = [] ∨ ∃ a ∈ ([] : List Ancestral), _ at word
    simp only [List.not_mem_nil,false_and,exists_false,or_false] at word
    cases n with
    | zero => contradiction
    | succ n =>
      cases (ProductionRows.mem_step_iff tb d _ v r).mp hr with
      | hyp s hs =>
        simp only [Prod.snd] at word
        rw [word]
        exact (show (normalizeDep [v.FORMULA],[]) ∈ localEdgeRoutes v es from List.mem_cons_self)
      | intro s mem ok seed =>
        have e := authorized_edge s (by apply List.mem_cons_self)
        have eq := crossing_dependencies t wf tb n hv e mem ok
        have ty := beq_iff_eq.mp (selected_typed s)
        apply List.mem_cons_of_mem
        apply List.mem_append_left
        apply List.mem_map.mpr
        refine ⟨_,e,?_⟩
        change (_,[]) = (_, _)
        simp only [Prod.snd] at word
        rw [word,eq]
        simp only [Use.edge,Deduction.DEPENDENCY,ty,dischargeAt]
      | elim s left right cm cn seed =>
        have e := authorized_edge s (by apply List.mem_cons_self)
        have f := authorized_edge s (by apply List.mem_cons_of_mem; apply List.mem_cons_self)
        have a := crossing_dependencies t wf tb n hv e left cm
        have b := crossing_dependencies t wf tb n hv f right cn
        apply List.mem_cons_of_mem
        apply List.mem_append_right
        apply List.mem_flatMap.mpr
        refine ⟨_,e,List.mem_map.mpr ⟨_,f,?_⟩⟩
        simp only [Prod.snd] at word
        rw [word,a,b]
        rfl
  have len := List.Subperm.length_le (List.subperm_of_subset (DLDS.Size.AuthorizedRouteBounds.evaluate_nodup tb d n v) sub)
  have count : (localEdgeRoutes v es).length = 1 + es.length + es.length * es.length := by
    simp [localEdgeRoutes,List.length_flatMap,Nat.add_comm,Nat.add_left_comm,Nat.add_assoc]
  rw [count] at len
  nlinarith [Nat.mul_le_mul inputs inputs]


open GraphProof DLDS.Compression.CoherentQuotient DLDS.Encoding.StoredPayload
open DLDS.Compression.CoherentQuotient.Size (listCost formulaCost vertexCost deductionCost routeCost rowCost certificateCost graphCost V D E R)
open DLDS.Search.Circuit.Permitted (widthFor)

/-- A polynomial in the node and formula-weight bounds for the complete graph-derived certificate. -/
def fullTreeCertificateBound (M F : Nat) : Nat :=
  68 * (6 + M*(1+V (M+1) F) + M*(1+E M F (M+1)) + M*(1+(2+V (M+1) F+7*(1+R M F))))

/-- A full-table certificate for an encoded closed proof has polynomial total bit length and at most seven routes per input node. -/
theorem full_tree_certificate_bounds (t : DLDS.NaturalDeduction.Tree) (formed : t.wellFormedB=true) (closed : t.dependencies=[])
    (M F : Nat) (nodes : t.nodeCount≤M) (formulas : ∀ f∈vocabulary t, formulaWeight f≤F) :
    let d := ndTreeToGraph t
    let k := ProductionRows.kernel (productions d)
    let c := Certificate.generateFor k d
    Valid d ∧ (∀ i ∈ Positions.positions d, Positions.check k d c i=true) ∧
      (c.rows.map (fun row => row.2.length)).sum ≤ 7*M ∧
      (DLDS.Encoding.BitCost.certificate.encode c).length ≤ fullTreeCertificateBound M F := by
  let d := ndTreeToGraph t
  let k := ProductionRows.kernel (productions d)
  let c := Certificate.generateFor k d
  have val := tree_valid t formed closed
  have pass := Certificate.generated_formation k d val
  have rows : c.rows = d.NODES.map (fun v => (v, _root_.DLDS.Compression.Output.evaluate (productions d) d (stdFuel d) v)) := by
    change Kernel.memoAt k d _ = _
    rw [kernel_memo_eq_spec k d val.1]
    rfl
  have valid := ValidOnGraph.tree_accepted t formed closed
  have attached := DLDS.Flow.OnGraph.domain_endpoints d valid.1
  have depBound (xs : Dep) (nd : xs.Nodup) (support : ∀ f∈xs, f∈vocabulary t) :
      listCost formulaCost xs ≤ D M F := by
    have h := DLDS.Compression.CoherentQuotient.Size.dependency_bound t F formulas xs nd support
    exact h.trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ ((vocabulary_le_nodes t).trans nodes)) 1)
  have vb (v : Vertex) (hv : v∈d.NODES) : vertexCost v ≤ V (M+1) F := by
    have origin := (encoded_route_rows t formed v hv).1
    have number := (encodeNDTreeAt_node_number_bounds (tree:=t) (level:=0) (next:=1) hv).2
    have level := DLDS.Flow.AuthorizedRunPayload.encoded_height t 0 1 v hv
    have ht := _root_.DLDS.Flow.Semantic.BranchingGrid.NDTree.height_le_nodeCount t
    have n := DLDS.Compression.CoherentQuotient.Size.width_bound v.NUMBER
    have l := DLDS.Compression.CoherentQuotient.Size.width_bound v.LEVEL
    have f := DLDS.Compression.CoherentQuotient.Size.formula_bound t F formulas v.FORMULA
       (List.mem_toFinset.mpr (List.mem_map.mpr ⟨v,hv,rfl⟩))
    simp only [vertexCost,origin,listCost,List.map_nil,List.sum_nil,V]
    omega
  have eb (e : Deduction) (he : e∈d.EDGES) : deductionCost e ≤ E M F (M+1) := by
    obtain ⟨hs,ht⟩ := attached e he
    have a := vb e.START hs
    have b := vb e.END ht
    obtain ⟨nd,support⟩ := original_label_support t 0 1 e he
    have dep := depBound _ nd (fun f hf => List.mem_toFinset.mpr (List.mem_map.mpr (support f hf)))
    simp only [deductionCost,ndTreeToGraph_edges_colour_zero t e he,show widthFor 0=1 from rfl,E]
    omega

  have rowCount : c.rows.length ≤ M := by
    rw [rows,List.length_map]
    exact (encodeNDTreeAt_nodes_length t 0 1).le.trans nodes
  have range (row : Vertex × List Route) (hr : row ∈ c.rows) :
      row.1 ∈ d.NODES ∧ row.2 = _root_.DLDS.Compression.Output.evaluate (productions d) d (stdFuel d) row.1 := by
    rw [rows] at hr
    obtain ⟨v,hv,rfl⟩ := List.mem_map.mp hr
    exact ⟨hv,rfl⟩
  have length (row : Vertex × List Route) (hr : row ∈ c.rows) : row.2.length ≤ 7 := by
    obtain ⟨hv, eq⟩ := range row hr
    rw [eq]
    exact full_tree_row_length t formed _ hv _
  have rb (row : Vertex × List Route) (hr : row ∈ c.rows) :
      rowCost row ≤ 2+V (M+1) F+7*(1+R M F) := by
    obtain ⟨hv,eq⟩ := range row hr
    have v := vb _ hv
    have each (r : Route) (hm : r ∈ row.2) : routeCost r ≤ R M F := by
      rw [eq] at hm
      obtain ⟨canon,support,word⟩ := DLDS.Size.CompactProof.route_fields (productions d) d val.1 _ _ hv r hm
      change r.2=[] ∨ ∃ a∈([] : List Ancestral), _ at word
      simp at word
      have bound := depBound r.1 canon.1 (fun f hf => List.mem_toFinset.mpr (support hf))
      simp only [routeCost,word,listCost,List.map_nil,List.sum_nil,R] at bound ⊢
      omega
    have rs := DLDS.Compression.CoherentQuotient.Size.list_bound row.2 routeCost (R M F) each
    have mul := Nat.mul_le_mul_right (1+R M F) (length row hr)
    unfold rowCost
    omega
  have nodeList : d.NODES.length ≤ M := (encodeNDTreeAt_nodes_length t 0 1).le.trans nodes
  have edgeList : d.EDGES.length ≤ M := by
    have h : d.EDGES.length+1=t.nodeCount := DLDS.Flow.AuthorizedRunPayload.encoded_edges t 0 1
    omega
  have listBudget {α : Type} (xs : List α) (cost : α → Nat) (b : Nat) (len : xs.length≤M)
      (each : ∀v∈xs, cost v≤b) : listCost cost xs ≤ 1+M*(1+b) :=
    (DLDS.Compression.CoherentQuotient.Size.list_bound xs cost b each).trans
      (Nat.add_le_add_left (Nat.mul_le_mul_right _ len) 1)
  have ns := listBudget _ _ _ nodeList vb
  have es := listBudget _ _ _ edgeList eb
  have rs := listBudget _ _ _ rowCount rb
  refine ⟨val,(Positions.positions_pass_iff ..).mpr pass,?_,?_⟩
  · have summ (xs : List (Vertex × List Route)) (all : ∀ x ∈ xs, x.2.length ≤ 7) :
        (xs.map (fun x => x.2.length)).sum ≤ 7*xs.length := by
      induction xs with
      | nil => simp
      | cons x xs ih =>
        have a := all x List.mem_cons_self
        have b := ih (fun y hy => all y (List.mem_cons_of_mem _ hy))
        simp only [List.map_cons,List.sum_cons,List.length_cons,Nat.mul_add,Nat.mul_one]
        omega
    exact (summ _ length).trans (Nat.mul_le_mul_left 7 rowCount)
  · rw [DLDS.Encoding.BitCost.certificate_length]
    apply (DLDS.Encoding.BitCost.Bounds.certificate_bound c).trans
    apply Nat.mul_le_mul_left
    change 1+(1+listCost vertexCost d.NODES+listCost deductionCost d.EDGES+1)+listCost rowCost c.rows ≤ _
    omega

open HamiltonianContext.Positional
private theorem checked_schema_bounds (g : HamiltonianContext.Positional.Graph) [DecidableRel g.edge]
    (noCycle : ¬ HasHamiltonianCycle g) (edge : Nat → Nat → Bool) (M : Nat)
    (same : schemaTree (adjacency g) g.n = schemaTree edge g.n)
    (nodeCap : (ndTreeToGraph (schemaTree edge g.n)).NODES.length ≤ M) :
    let t := schemaTree edge g.n
    let d := ndTreeToGraph t
    let k := ProductionRows.kernel (productions d)
    let c := Certificate.generateFor k d
    Valid d ∧ (∀ i ∈ Positions.positions d, Positions.check k d c i=true) ∧
      (c.rows.map (fun row => row.2.length)).sum ≤ 7*M ∧
      (DLDS.Encoding.BitCost.certificate.encode c).length ≤ fullTreeCertificateBound M (schemaVertexWeightBound g.n) := by
  obtain ⟨formed,closed,_⟩ := schema_tree_proof g noCycle
  rw [same] at formed closed
  change (encodeNDTreeAt _ 0 1).nodes.length ≤ M at nodeCap
  rw [encodeNDTreeAt_nodes_length] at nodeCap
  exact full_tree_certificate_bounds _ formed closed _ _ nodeCap (by rw [←same]; exact schema_vocabulary_weight g noCycle)

/-- Complete graph-derived certificate with explicit route and bit bounds for the empty graph family. -/
theorem schema_empty_certificate (n : Nat) (enough : 3 ≤ n) :
    let t := schemaTree (fun _ _ => false) n
    let d := ndTreeToGraph t
    let k := ProductionRows.kernel (productions d)
    let c := Certificate.generateFor k d
    let M := 3*n^3+8*n^2+13*n+6
    Valid d ∧ (∀ i ∈ Positions.positions d, Positions.check k d c i=true) ∧
    (c.rows.map (fun row => row.2.length)).sum ≤ 7*M ∧
    (DLDS.Encoding.BitCost.certificate.encode c).length ≤ fullTreeCertificateBound M (schemaVertexWeightBound n) := by
  classical
  exact checked_schema_bounds (formalGraph (EmptyGraph.source n) (EmptyGraph.graph_checked n enough))
    (EmptyGraph.no_hamiltonian_cycle n enough) (fun _ _ => false) (3*n^3+8*n^2+13*n+6) (empty_graph_schema n enough) (schema_empty_nodes n)

/-- Complete graph-derived certificate with explicit route and bit bounds for the path graph family. -/
theorem schema_path_certificate (n : Nat) (enough : 3 ≤ n) :
    let t := schemaTree PathGraph.adjacent n
    let d := ndTreeToGraph t
    let k := ProductionRows.kernel (productions d)
    let c := Certificate.generateFor k d
    let M := 32*(n+1)^4+3*n^3+3*n
    Valid d ∧ (∀ i ∈ Positions.positions d, Positions.check k d c i=true) ∧
    (c.rows.map (fun row => row.2.length)).sum ≤ 7*M ∧
    (DLDS.Encoding.BitCost.certificate.encode c).length ≤ fullTreeCertificateBound M (schemaVertexWeightBound n) := by
  classical
  exact checked_schema_bounds (formalGraph (PathGraph.source n) (PathGraph.source_checked n enough))
    (PathGraph.no_hamiltonian_cycle n enough) PathGraph.adjacent (32*(n+1)^4+3*n^3+3*n) (path_graph_schema n enough) (schema_path_nodes n)

end DLDS.NonHamiltonicity
