import DLDS.Compression.Export.CompactCostBasis

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Encoding.BitCost
namespace DLDS.Flow.Compact

def entryCount (k A : Nat) := nodeBudget k*(1+nodeBudget k^2+nodeBudget k^4)*(A+2)
def graphBudget (k A : Nat) := 3+nodeBudget k*(2+vertexBudget k)+
  nodeBudget k^2*(2+edgeBudget k)+A*(2+ancestorBudget k)
def routeBudget (k : Nat) := dependencyBudget k+wordBudget k
def lineBudget (k A : Nat) := vertexBudget k+1+(1+A*heightBudget k)*(2+routeBudget k)
def literalBudget (k A : Nat) := 2*graphBudget k A+
  (1+entryCount k A*(2+entryBudget k))+(1+nodeBudget k*(2+lineBudget k A))
def ancestryCount (k : Nat) := (package k).graph.PATHS.length
def literalSize (k : Nat) := (DLDS.Encoding.encode (package k)).length

theorem route_bits (k fuel : Nat) (v : Vertex) (hv : v ∈ (package k).graph.NODES)
    (r : _root_.DLDS.Flow.Routes.Route) (hr : r ∈ DLDS.Flow.ProductionRows.evaluate (package k).productionList (package k).graph fuel v) :
    DLDS.Encoding.BitCost.Cost.route r ≤ routeBudget k := by
  have ds := route_dependency_support k fuel v hv r hr
  have dep := dependency_bits k r.1 ds.1 ds.2
  have residual := (DLDS.Flow.ProductionRows.evaluate_basis_represented _ _ fuel v r hr).2.2
  have colours : ∀ c ∈ r.2, DLDS.Encoding.BitCost.Cost.numeral c ≤ colourBudget k := by
    rcases residual with empty | ⟨a,ha,suffix⟩
    · simp [empty]
    · exact fun c hc => path_colour_bits k a ha c (suffix.subset hc)
  have word := (list_bits_bound _ _ _ colours).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ (route_words k fuel v hv r hr)) 1)
  change DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral r.2 ≤ wordBudget k at word
  unfold DLDS.Encoding.BitCost.Cost.route routeBudget
  omega

theorem certificate_rows (k : Nat) : (package k).certificate.rows =
    (package k).graph.NODES.map (fun v => (v,DLDS.Flow.ProductionRows.evaluate (package k).productionList
      (package k).graph (stdFuel (package k).graph) v)) := by
  rw [show (package k).certificate = _ from generated (DLDS.Compression.Output.execute k).state]
  change DLDS.Flow.Kernel.memoAt (DLDS.Flow.ProductionRows.kernel (package k).productionList) (package k).graph _ = _
  rw [DLDS.Flow.kernel_memo_eq_spec _ _ (hc_valid k).1]
  rfl

theorem graph_bits (k : Nat) : DLDS.Encoding.BitCost.Cost.graph (package k).graph ≤ graphBudget k (ancestryCount k) := by
  have n := (list_bits_bound _ _ _ (vertex_bits k)).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ (nodes k)) 1)
  have e := (list_bits_bound _ _ _ (edge_bits k)).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ (edges k)) 1)
  have a := list_bits_bound _ _ _ (ancestor_bits k)
  unfold DLDS.Encoding.BitCost.Cost.graph graphBudget ancestryCount nodeBudget
  omega

theorem productionList_bits (k : Nat) : DLDS.Encoding.BitCost.Cost.productionList (package k).productionList ≤
    1+entryCount k (ancestryCount k)*(2+entryBudget k) :=
  (list_bits_bound _ _ _ (entry_bits k)).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ (productionList_entries k)) 1)

theorem line_bits (k : Nat) (v : Vertex) (hv : v ∈ (package k).graph.NODES) :
    DLDS.Encoding.BitCost.Cost.row (v,DLDS.Flow.ProductionRows.evaluate (package k).productionList (package k).graph
      (stdFuel (package k).graph) v) ≤ lineBudget k (ancestryCount k) := by
  have vertex := vertex_bits k v hv
  have routes := (list_bits_bound _ _ _ (route_bits k (stdFuel (package k).graph) v hv)).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ (row_length k (stdFuel (package k).graph) v hv)) 1)
  simp only [DLDS.Encoding.BitCost.Cost.row,lineBudget,ancestryCount,heightBudget,Prod.fst,Prod.snd]
  omega

theorem literal_bound (k : Nat) : literalSize k ≤ literalBudget k (ancestryCount k) := by
  have rows : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.row (package k).certificate.rows ≤
      1+nodeBudget k*(2+lineBudget k (ancestryCount k)) := by
    rw [certificate_rows]
    have each : ∀ row ∈ (package k).graph.NODES.map (fun v => (v,
        DLDS.Flow.ProductionRows.evaluate (package k).productionList (package k).graph (stdFuel (package k).graph) v)),
        DLDS.Encoding.BitCost.Cost.row row ≤ lineBudget k (ancestryCount k) := by
      intro row h
      obtain ⟨v,hv,rfl⟩ := List.mem_map.mp h
      exact line_bits k v hv
    have bound := list_bits_bound _ _ _ each
    simp only [List.length_map] at bound
    exact bound.trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ (nodes k)) 1)
  have graph := graph_bits k
  have productionList := productionList_bits k
  have declared : (package k).certificate.graph = (package k).graph := rfl
  unfold literalSize
  rw [DLDS.Encoding.BitCost.package_length]
  unfold DLDS.Encoding.BitCost.Cost.package DLDS.Encoding.BitCost.Cost.certificate
  rw [declared]
  unfold literalBudget
  omega


end DLDS.Flow.Compact
