import DLDS.Compression.Export.CompactColours
import DLDS.Compression.Export.CompactLabels
import DLDS.Compression.Export.CompactReferences

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost
namespace DLDS.Flow.Compact

def nodeBudget (k : Nat) := (3*k+2)*(4*k+2)
def heightBudget (k : Nat) := 3*k+1
def formulaBudget (k : Nat) := 68*DLDS.Compression.CoherentQuotient.familyF k
def colourBudget (k : Nat) := 6*k+7
def dependencyBudget (k : Nat) := 1+(4*k+2)*(2+formulaBudget k)
def wordBudget (k : Nat) := 1+heightBudget k*(2+colourBudget k)
def edgeBudget (k : Nat) := 2*vertexBudget k+colourBudget k+dependencyBudget k
def ancestorBudget (k : Nat) := 2*vertexBudget k+wordBudget k
def useBudget (k : Nat) := vertexBudget k+colourBudget k+dependencyBudget k
def seedBudget (k : Nat) := 1+vertexBudget k+wordBudget k
def entryBudget (k : Nat) := vertexBudget k+5+formulaBudget k+2*useBudget k+seedBudget k

theorem list_bits_bound {α : Type} (xs : List α) (cost : α → Nat) (B : Nat) (each : ∀ x ∈ xs, cost x ≤ B) :
    DLDS.Encoding.BitCost.Cost.list cost xs ≤ 1+xs.length*(2+B) := by
  have header := DLDS.Encoding.BitCost.Bounds.numeral_prefix xs.length
  have data := DLDS.Search.Circuit.sum_map_bound xs cost B each
  unfold DLDS.Encoding.BitCost.Cost.list
  nlinarith

theorem colour_bits (k : Nat) (e : Deduction) (he : e ∈ (package k).graph.EDGES) :
    DLDS.Encoding.BitCost.Cost.numeral e.COLOUR ≤ colourBudget k := by
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp he
  have bound := hc_colour_bound k prior ho
  have binary := DLDS.Flow.PastErasure.tree_binary_bound (DLDS.Size.SharingFamily.tree k)
  have width : prior.COLOUR.size ≤ (DLDS.Size.SharingFamily.tree k).height+2 := by
    apply Nat.size_le.mpr
    rw [show (DLDS.Size.SharingFamily.tree k).height+2 = ((DLDS.Size.SharingFamily.tree k).height+1)+1 by omega,pow_succ]
    omega
  rw [DLDS.Size.SharingFamily.tree_height] at width
  change 2*prior.COLOUR.size+1 ≤ 6*k+7
  omega

theorem walk_colour_bits {d source word target} (walk : DLDS.Flow.AuthorizedColourWalk.Walk d source word target)
    (B : Nat) (bound : ∀ e ∈ d.EDGES, DLDS.Encoding.BitCost.Cost.numeral e.COLOUR ≤ B) :
    ∀ c ∈ word, DLDS.Encoding.BitCost.Cost.numeral c ≤ B := by
  induction walk with
  | nil => simp
  | cons edge tail ih =>
    intro c hc
    rcases List.mem_cons.mp hc with rfl | rest
    · exact bound _ edge
    · exact ih c rest

theorem path_colour_bits (k : Nat) (a : Ancestral) (ha : a ∈ (package k).graph.PATHS) :
    ∀ c ∈ a.COLOURS, DLDS.Encoding.BitCost.Cost.numeral c ≤ colourBudget k :=
  walk_colour_bits (realized k a ha) _ (colour_bits k)

theorem path_bits (k : Nat) (a : Ancestral) (ha : a ∈ (package k).graph.PATHS) :
    DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral a.COLOURS ≤ wordBudget k :=
  (list_bits_bound _ _ _ (path_colour_bits k a ha)).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ (path_words k a ha)) 1)

theorem dependency_bits (k : Nat) (dep : Dep) (nodup : dep.Nodup)
    (supported : ∀ f ∈ dep, f ∈ DLDS.Compression.CoherentQuotient.vocabulary (DLDS.Size.SharingFamily.tree k)) :
    DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula dep ≤ dependencyBudget k := by
  have count : dep.length ≤ 4*k+2 := by
    rw [← List.toFinset_card_of_nodup nodup]
    exact (Finset.card_le_card (fun f hf => supported f (List.mem_toFinset.mp hf))).trans
      (DLDS.Size.SharingFamily.vocabulary k)
  have each : ∀ f ∈ dep, DLDS.Encoding.BitCost.Cost.formula f ≤ formulaBudget k := by
    intro f hf
    exact (DLDS.Encoding.BitCost.Bounds.formula_weight f).trans
      (Nat.mul_le_mul_left _ (DLDS.Compression.CoherentQuotient.family_formula_bound k f (supported f hf)))
  exact (list_bits_bound _ _ _ each).trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ count) 1)

theorem edge_bits (k : Nat) (e : Deduction) (he : e ∈ (package k).graph.EDGES) :
    DLDS.Encoding.BitCost.Cost.deduction e ≤ edgeBudget k := by
  have a := vertex_bits k e.START ((hc_graph_supported k).1 e he).1
  have b := vertex_bits k e.END ((hc_graph_supported k).1 e he).2
  have c := colour_bits k e he
  have d := dependency_bits k e.DEPENDENCY (label_support k e he).1 (label_support k e he).2
  unfold DLDS.Encoding.BitCost.Cost.deduction edgeBudget
  omega

theorem ancestor_bits (k : Nat) (a : Ancestral) (ha : a ∈ (package k).graph.PATHS) :
    DLDS.Encoding.BitCost.Cost.ancestor a ≤ ancestorBudget k := by
  have s := vertex_bits k a.START ((hc_graph_supported k).2 a ha).1
  have e := vertex_bits k a.END ((hc_graph_supported k).2 a ha).2
  have w := path_bits k a ha
  unfold DLDS.Encoding.BitCost.Cost.ancestor ancestorBudget
  omega

theorem use_bits (k : Nat) (e) (he : e ∈ (package k).productionList) (u : Use Vertex) (hu : u ∈ e.2.inputs) :
    DLDS.Encoding.BitCost.Cost.use u ≤ useBudget k := by
  have edge := DLDS.Size.AuthorizedExportResources.canonical_use _ _ e he u hu
  have v := vertex_bits k u.port ((references k e he).2.1 u hu)
  have c := colour_bits k (u.edge id e.1) edge
  have d := dependency_bits k u.label (label_support k _ edge).1 (label_support k _ edge).2
  change DLDS.Encoding.BitCost.Cost.numeral u.colour ≤ _ at c
  unfold DLDS.Encoding.BitCost.Cost.use useBudget
  omega

theorem seed_bits (k : Nat) (e) (he : e ∈ (package k).productionList) (s : Seed Vertex) (hs : s ∈ e.2.seeds) :
    DLDS.Encoding.BitCost.Cost.seed s ≤ seedBudget k := by
  cases s with
  | plain => simp only [DLDS.Encoding.BitCost.Cost.seed,seedBudget]; omega
  | addressed start word =>
    have auth := authorized k e he
    simp only [DLDS.Flow.ProductionRows.authorizedB,Bool.and_eq_true] at auth
    have found : path start e.1 word ∈ (package k).graph.PATHS := by
      simpa only [DLDS.Flow.ProductionRows.seedBoundB,List.contains_iff_mem] using List.all_eq_true.mp auth.2 _ hs
    have v := vertex_bits k start ((hc_graph_supported k).2 _ found).1
    have w := path_bits k _ found
    change DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral word ≤ _ at w
    simp only [DLDS.Encoding.BitCost.Cost.seed,seedBudget]
    omega

theorem entry_bits (k : Nat) (e) (he : e ∈ (package k).productionList) : DLDS.Encoding.BitCost.Cost.entry e ≤ entryBudget k := by
  have v := vertex_bits k e.1 (references k e he).1
  have slots := productionList_slots k e he
  have seeds := (list_bits_bound e.2.seeds DLDS.Encoding.BitCost.Cost.seed (seedBudget k) (seed_bits k e he)).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ slots.2) 1)
  have uses := use_bits k e he
  have auth := authorized k e he
  simp only [DLDS.Flow.ProductionRows.authorizedB,Bool.and_eq_true] at auth
  have formula := formula_bits k e.1 (references k e he).1
  rcases e with ⟨x,p⟩
  cases p with
  | hyp ss =>
    simp only [DLDS.Encoding.BitCost.Cost.entry,DLDS.Encoding.BitCost.Cost.rule,Rule.seeds] at *
    unfold entryBudget formulaBudget
    omega
  | intro a u ss =>
    have use := uses u (by simp [Rule.inputs])
    have typed : x.FORMULA = a >> u.port.FORMULA := by
      simpa only [DLDS.Flow.ProductionRows.typedB,beq_iff_eq] using auth.1.1
    rw [typed] at formula
    simp only [DLDS.Encoding.BitCost.Cost.formula,DLDS.Encoding.BitCost.Cost.entry,DLDS.Encoding.BitCost.Cost.rule,Rule.seeds] at *
    unfold entryBudget formulaBudget
    omega
  | elim m n ss =>
    have major := uses m (by simp [Rule.inputs])
    have minor := uses n (by simp [Rule.inputs])
    simp only [DLDS.Encoding.BitCost.Cost.entry,DLDS.Encoding.BitCost.Cost.rule,Rule.seeds] at *
    unfold entryBudget formulaBudget
    omega

end DLDS.Flow.Compact
