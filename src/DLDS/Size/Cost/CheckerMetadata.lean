import DLDS.Size.Cost.CheckerLocalBounds

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost DLDS.Size.VerifyCost DLDS.Flow.Certificate
namespace DLDS.Size.CheckerCost

def graphRun (a b : Graph) : Bool × Nat :=
  let ns := listEqRun vertexRun a.NODES b.NODES
  let es := listEqRun deductionRun a.EDGES b.EDGES
  let ps := listEqRun ancestorRun a.PATHS b.PATHS
  (ns.1 && es.1 && ps.1,16+ns.2+es.2+ps.2)

theorem graph_result (a b : Graph) : (graphRun a b).1 = decide (a=b) := by
  simp only [graphRun,listEq_result vertexRun vertex_result,listEq_result deductionRun deduction_result,
    listEq_result ancestorRun ancestor_result]
  cases a; cases b; simp [Bool.and_assoc]

theorem graph_bound (a b : Graph) : (graphRun a b).2 ≤ 80*(DLDS.Encoding.BitCost.Cost.graph a+DLDS.Encoding.BitCost.Cost.graph b) := by
  have n := listEq_bound vertexRun DLDS.Encoding.BitCost.Cost.vertex 32 vertex_positive vertex_bound a.NODES b.NODES
  have e := listEq_bound deductionRun DLDS.Encoding.BitCost.Cost.deduction 64 deduction_positive deduction_bound a.EDGES b.EDGES
  have p := listEq_bound ancestorRun DLDS.Encoding.BitCost.Cost.ancestor 64 ancestor_positive ancestor_bound a.PATHS b.PATHS
  dsimp only [graphRun]
  unfold DLDS.Encoding.BitCost.Cost.graph DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral mass at *; omega

def metadataRun (p : DLDS.Package) : Bool × Nat :=
  let g := graphRun p.certificate.graph p.graph
  if g.1 then
    let ks := mapRun (fun e : Vertex × List _root_.DLDS.Flow.Routes.Route => (e.1,8)) p.certificate.rows
    let k := listEqRun vertexRun ks.1 p.graph.NODES
    (k.1,8+g.2+ks.2+k.2)
  else (false,8+g.2)

theorem metadata_result (p : DLDS.Package) :
    (metadataRun p).1 = _root_.DLDS.Flow.Certificate.formedB p.graph p.certificate := by
  simp only [metadataRun,graph_result,map_result,listEq_result vertexRun vertex_result,_root_.DLDS.Flow.Certificate.formedB]
  split <;> simp_all

/-- Returns the root-check result and its cost. A vertex with no outgoing deduction needs a nonempty stored row whose routes all have empty dependencies and empty words. -/
def rootRun (p : DLDS.Package) (v : Vertex) : Bool × Nat :=
  let o := outgoingRun v p.graph.EDGES
  if o.1.isEmpty then
    let r := lookupRun p.certificate.rows v
    if r.1.isEmpty then (false,16+o.2+r.2)
    else let a := allRun (fun r : _root_.DLDS.Flow.Routes.Route => (r.1.isEmpty && r.2.isEmpty,8)) r.1
         (a.1,16+o.2+r.2+a.2)
  else (true,8+o.2)

theorem root_result (p : DLDS.Package) (v : Vertex) :
    (rootRun p v).1 = (!(Graph.neighborhood.outgoing v p.graph).isEmpty ||
      (!(_root_.DLDS.Flow.Certificate.row p.certificate v).isEmpty &&
        (_root_.DLDS.Flow.Certificate.row p.certificate v).all fun r => r.1.isEmpty && r.2.isEmpty)) := by
  simp only [rootRun,outgoing_result,lookup_result,all_result,_root_.DLDS.Flow.Certificate.row,Graph.neighborhood.outgoing]
  split <;> simp_all
  split <;> simp_all

def rootsRun (p : DLDS.Package) := allRun (rootRun p) p.graph.NODES

theorem roots_result (p : DLDS.Package) :
    (rootsRun p).1 = _root_.DLDS.Flow.Certificate.rootsClosedB p.graph p.certificate := by
  simp [rootsRun,all_result,root_result,_root_.DLDS.Flow.Certificate.rootsClosedB]

def metadataBudget (K : Nat) := 256*(K+1)^2
def rootsBudget (K : Nat) := K*(56+2*lookupBudget (K+1)+16*(K+1))+8

theorem metadata_bound (p : DLDS.Package) :
    (metadataRun p).2 ≤ metadataBudget (DLDS.Encoding.BitCost.Cost.package p) := by
  let K := DLDS.Encoding.BitCost.Cost.package p
  have gc : (graphRun p.certificate.graph p.graph).2 ≤ 160*K := by
    apply (graph_bound _ _).trans
    dsimp [K,DLDS.Encoding.BitCost.Cost.package,DLDS.Encoding.BitCost.Cost.certificate]; omega
  have rc := list_count DLDS.Encoding.BitCost.Cost.row (fun e => by unfold DLDS.Encoding.BitCost.Cost.row DLDS.Encoding.BitCost.Cost.vertex; omega) p.certificate.rows
  have rn : p.certificate.rows.length ≤ K := by dsimp [K,DLDS.Encoding.BitCost.Cost.package,DLDS.Encoding.BitCost.Cost.certificate,DLDS.Encoding.BitCost.Cost.list]; omega
  have mc := map_bound (fun e : Vertex × List _root_.DLDS.Flow.Routes.Route => (e.1,8)) p.certificate.rows 8 (by simp)
  have kc := listEq_bound vertexRun DLDS.Encoding.BitCost.Cost.vertex 32 vertex_positive vertex_bound
    (mapRun (fun e : Vertex × List _root_.DLDS.Flow.Routes.Route => (e.1,8)) p.certificate.rows).1 p.graph.NODES
  have ks : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.vertex (p.certificate.rows.map Prod.fst) ≤ (K+2)*K+1 := by
    apply literal_uniform DLDS.Encoding.BitCost.Cost.vertex _ K K (by simpa using rn)
    intro x hx; obtain ⟨e,he,rfl⟩ := List.mem_map.mp hx
    have ec := member_cost DLDS.Encoding.BitCost.Cost.row p.certificate.rows e he
    simp only [DLDS.Encoding.BitCost.Cost.row] at ec; dsimp [K,DLDS.Encoding.BitCost.Cost.package,DLDS.Encoding.BitCost.Cost.certificate]; omega
  have ns : mass DLDS.Encoding.BitCost.Cost.vertex p.graph.NODES ≤ K := by dsimp [mass,K,DLDS.Encoding.BitCost.Cost.package,DLDS.Encoding.BitCost.Cost.graph,DLDS.Encoding.BitCost.Cost.list]; omega
  rw [map_result] at kc
  have km : mass DLDS.Encoding.BitCost.Cost.vertex (p.certificate.rows.map Prod.fst) ≤ (K+2)*K+1 := by
    unfold mass DLDS.Encoding.BitCost.Cost.list at *; omega
  dsimp only [metadataRun]; split <;> dsimp only
  · unfold metadataBudget; change _ ≤ 256*(K+1)^2
    rw [map_result]
    nlinarith
  · unfold metadataBudget; change _ ≤ 256*(K+1)^2; nlinarith

theorem root_bound (p : DLDS.Package) (v : Vertex) (hv : v ∈ p.graph.NODES) :
    (rootRun p v).2 ≤ 48+2*lookupBudget (DLDS.Encoding.BitCost.Cost.package p+1)+16*(DLDS.Encoding.BitCost.Cost.package p+1) := by
  let K := DLDS.Encoding.BitCost.Cost.package p+1
  have vs : DLDS.Encoding.BitCost.Cost.vertex v ≤ K := by have := graph_node_size p.graph v hv; dsimp [K,DLDS.Encoding.BitCost.Cost.package]; omega
  have es : ∀ e ∈ p.graph.EDGES, DLDS.Encoding.BitCost.Cost.vertex e.START ≤ K := by
    intro e he; have h := graph_edge_size p.graph e he
    unfold DLDS.Encoding.BitCost.Cost.deduction at h; dsimp [K,DLDS.Encoding.BitCost.Cost.package]; omega
  have oc := outgoing_bound v p.graph.EDGES K vs es
  have en : p.graph.EDGES.length ≤ K := by have := graph_edges_length p.graph; dsimp [K,DLDS.Encoding.BitCost.Cost.package]; omega
  have ob : (outgoingRun v p.graph.EDGES).2 ≤ lookupBudget K := by
    apply oc.trans; unfold lookupBudget; rw [Nat.add_comm 8 (64*K)]; gcongr
  have lc := package_lookup_bound p v K (by rfl) vs
  have rn : (lookupRun p.certificate.rows v).1.length ≤ K := by
    rw [lookup_result]; exact package_rows_length p K (by rfl) v
  have ac := all_bound (fun r : _root_.DLDS.Flow.Routes.Route => (r.1.isEmpty && r.2.isEmpty,8))
    (lookupRun p.certificate.rows v).1 8 (by simp)
  dsimp only [rootRun]; split
  · split <;> dsimp only <;> change _ ≤ 48+2*lookupBudget K+16*K <;> omega
  · change _ ≤ 48+2*lookupBudget K+16*K; omega

theorem roots_bound (p : DLDS.Package) :
    (rootsRun p).2 ≤ rootsBudget (DLDS.Encoding.BitCost.Cost.package p) := by
  have c := all_bound (rootRun p) p.graph.NODES
    (48+2*lookupBudget (DLDS.Encoding.BitCost.Cost.package p+1)+16*(DLDS.Encoding.BitCost.Cost.package p+1)) (root_bound p)
  have n : p.graph.NODES.length ≤ DLDS.Encoding.BitCost.Cost.package p := by
    have := graph_nodes_length p.graph; unfold DLDS.Encoding.BitCost.Cost.package; omega
  dsimp only [rootsRun]
  apply c.trans
  unfold rootsBudget
  have hc : 8+(48+2*lookupBudget (DLDS.Encoding.BitCost.Cost.package p+1)+16*(DLDS.Encoding.BitCost.Cost.package p+1)) =
      56+2*lookupBudget (DLDS.Encoding.BitCost.Cost.package p+1)+16*(DLDS.Encoding.BitCost.Cost.package p+1) := by omega
  rw [hc]; gcongr

end DLDS.Size.CheckerCost
