import DLDS.Flow.Routes.ProductionRows

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.PastErasure

def vertex (v : Vertex) : Vertex := {v with PAST := []}
def deduction (e : Deduction) : Deduction := edge (vertex e.START) (vertex e.END) e.COLOUR e.DEPENDENCY
def ancestor (a : Ancestral) : Ancestral := path (vertex a.START) (vertex a.END) a.COLOURS
def graph (d : Graph) : Graph := ⟨d.NODES.map vertex,d.EDGES.map deduction,d.PATHS.map ancestor⟩
def entry (e : Vertex × DLDS.Flow.ProductionRows.Production) := (vertex e.1,e.2.map vertex)
def productionList (xs : DLDS.Flow.ProductionRows.ProductionEntries) : DLDS.Flow.ProductionRows.ProductionEntries := xs.map entry

def NumberUnique (d : Graph) : Prop := ∀ u ∈ d.NODES, ∀ v ∈ d.NODES, u.NUMBER = v.NUMBER → u=v
def GraphSupported (d : Graph) : Prop :=
  (∀ e ∈ d.EDGES, e.START ∈ d.NODES ∧ e.END ∈ d.NODES) ∧
  (∀ a ∈ d.PATHS, a.START ∈ d.NODES ∧ a.END ∈ d.NODES)
def ProductionSupported (d : Graph) (v : Vertex) (p : DLDS.Flow.ProductionRows.Production) : Prop :=
  v ∈ d.NODES ∧ (∀ u ∈ p.inputs, u.port ∈ d.NODES) ∧
    (∀ start word, Seed.addressed start word ∈ p.seeds → start ∈ d.NODES)
def ProductionsSupported (d : Graph) (xs : DLDS.Flow.ProductionRows.ProductionEntries) : Prop :=
  ∀ e ∈ xs, ProductionSupported d e.1 e.2

@[simp] theorem vertex_formula (v : Vertex) : (vertex v).FORMULA = v.FORMULA := rfl
@[simp] theorem vertex_hyp (v : Vertex) : (vertex v).HYPOTHESIS = v.HYPOTHESIS := rfl

theorem vertex_injective (d : Graph) (unique : NumberUnique d) {u v : Vertex}
    (hu : u ∈ d.NODES) (hv : v ∈ d.NODES) : vertex u = vertex v ↔ u=v := by
  constructor
  · intro eq
    have h := congrArg Vertex.NUMBER eq
    exact unique u hu v hv h
  · exact congrArg vertex

theorem vertex_beq (d : Graph) (unique : NumberUnique d) {u v : Vertex}
    (hu : u ∈ d.NODES) (hv : v ∈ d.NODES) : (vertex u == vertex v) = (u == v) := by
  apply Bool.eq_iff_iff.mpr
  simpa only [beq_iff_eq] using vertex_injective d unique hu hv

theorem vertex_mem (d : Graph) (v : Vertex) (hv : v ∈ d.NODES) : vertex v ∈ (graph d).NODES :=
  List.mem_map.mpr ⟨v,hv,rfl⟩

theorem deduction_injective (d : Graph) (unique : NumberUnique d) {e f : Deduction}
    (es : e.START ∈ d.NODES) (et : e.END ∈ d.NODES) (fs : f.START ∈ d.NODES) (ft : f.END ∈ d.NODES)
    (eq : deduction e = deduction f) : e=f := by
  have a := (vertex_injective d unique es fs).mp (congrArg Deduction.START eq)
  have b := (vertex_injective d unique et ft).mp (congrArg Deduction.END eq)
  have c := congrArg Deduction.COLOUR eq
  have l := congrArg Deduction.DEPENDENCY eq
  change e.COLOUR=f.COLOUR at c
  change e.DEPENDENCY=f.DEPENDENCY at l
  cases e; cases f; simp_all

theorem ancestor_injective (d : Graph) (unique : NumberUnique d) {a b : Ancestral}
    (as' : a.START ∈ d.NODES) (at' : a.END ∈ d.NODES) (bs : b.START ∈ d.NODES) (bt : b.END ∈ d.NODES)
    (eq : ancestor a = ancestor b) : a=b := by
  have x := (vertex_injective d unique as' bs).mp (congrArg Ancestral.START eq)
  have y := (vertex_injective d unique at' bt).mp (congrArg Ancestral.END eq)
  have z := congrArg Ancestral.COLOURS eq
  change a.COLOURS=b.COLOURS at z
  cases a; cases b; simp_all

theorem edge_mem (d : Graph) (unique : NumberUnique d) (support : GraphSupported d)
    (e : Deduction) (hs : e.START ∈ d.NODES) (ht : e.END ∈ d.NODES) :
    deduction e ∈ (graph d).EDGES ↔ e ∈ d.EDGES := by
  constructor
  · intro h; obtain ⟨f,hf,eq⟩ := List.mem_map.mp h
    have same := deduction_injective d unique (support.1 f hf).1 (support.1 f hf).2 hs ht eq
    simpa only [same] using hf
  · intro h; exact List.mem_map.mpr ⟨e,h,rfl⟩

theorem record_mem (d : Graph) (unique : NumberUnique d) (support : GraphSupported d)
    (a : Ancestral) (hs : a.START ∈ d.NODES) (ht : a.END ∈ d.NODES) :
    ancestor a ∈ (graph d).PATHS ↔ a ∈ d.PATHS := by
  constructor
  · intro h; obtain ⟨b,hb,eq⟩ := List.mem_map.mp h
    have same := ancestor_injective d unique (support.2 b hb).1 (support.2 b hb).2 hs ht eq
    simpa only [same] using hb
  · intro h; exact List.mem_map.mpr ⟨a,h,rfl⟩

theorem filter_map_on {α β} (xs : List α) (f : α → β) (p : β → Bool) (q : α → Bool)
    (agree : ∀ x ∈ xs, p (f x) = q x) : (xs.map f).filter p = (xs.filter q).map f := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      simp only [List.map_cons,List.filter_cons,agree x (by simp)]
      rw [ih (fun y hy => agree y (List.mem_cons_of_mem x hy))]
      split <;> rfl

theorem incoming (d : Graph) (unique : NumberUnique d) (support : GraphSupported d) (v : Vertex) (hv : v ∈ d.NODES) :
    Graph.neighborhood.incoming (vertex v) (graph d) = (Graph.neighborhood.incoming v d).map deduction := by
  rw [incoming_eq_filter,incoming_eq_filter]
  apply filter_map_on
  intro e he
  apply Bool.eq_iff_iff.mpr
  simpa only [decide_eq_true_eq] using vertex_injective d unique (support.1 e he).2 hv

theorem outgoing (d : Graph) (unique : NumberUnique d) (support : GraphSupported d) (v : Vertex) (hv : v ∈ d.NODES) :
    Graph.neighborhood.outgoing (vertex v) (graph d) = (Graph.neighborhood.outgoing v d).map deduction := by
  rw [outgoing_eq_filter,outgoing_eq_filter]
  apply filter_map_on
  intro e he
  apply Bool.eq_iff_iff.mpr
  simpa only [decide_eq_true_eq] using vertex_injective d unique (support.1 e he).1 hv

theorem use_incoming (d : Graph) (unique : NumberUnique d) (support : GraphSupported d)
    (v : Vertex) (hv : v ∈ d.NODES) (u : Use Vertex) (hu : u.port ∈ d.NODES) :
    (u.map vertex).edge id (vertex v) ∈ Graph.neighborhood.incoming (vertex v) (graph d) ↔
      u.edge id v ∈ Graph.neighborhood.incoming v d := by
  rw [incoming_eq_filter,incoming_eq_filter]
  simp only [List.mem_filter,decide_eq_true_eq]
  change (deduction (u.edge id v) ∈ (graph d).EDGES ∧ vertex v=vertex v) ↔ (_ ∧ v=v)
  simp only [and_true]
  exact edge_mem d unique support (u.edge id v) hu hv

theorem all_congr_on {α} (xs : List α) (p q : α → Bool)
    (agree : ∀ x ∈ xs, p x=q x) : xs.all p=xs.all q := by
  apply Bool.eq_iff_iff.mpr
  simp only [List.all_eq_true]
  constructor
  · intro h x hx; rw [← agree x hx]; exact h x hx
  · intro h x hx; rw [agree x hx]; exact h x hx

theorem guard (d : Graph) (unique : NumberUnique d) (support : GraphSupported d)
    (v : Vertex) (p : DLDS.Flow.ProductionRows.Production) (ps : ProductionSupported d v p) :
    DLDS.Flow.ProductionRows.authorizedB (graph d) (vertex v) (p.map vertex) = DLDS.Flow.ProductionRows.authorizedB d v p := by
  have typed : DLDS.Flow.ProductionRows.typedB (vertex v) (p.map vertex) = DLDS.Flow.ProductionRows.typedB v p := by
    cases p <;> rfl
  have seeds : ∀ s ∈ p.seeds, DLDS.Flow.ProductionRows.seedBoundB (graph d) (vertex v) (s.map vertex) = DLDS.Flow.ProductionRows.seedBoundB d v s := by
    intro s hs
    cases s with
    | plain => rfl
    | addressed start word =>
        apply Bool.eq_iff_iff.mpr
        simpa only [DLDS.Flow.ProductionRows.seedBoundB,Seed.map,ancestor,List.contains_iff_mem] using
          record_mem d unique support (path start v word) (ps.2.2 start word hs) ps.1
  simp only [DLDS.Flow.ProductionRows.authorizedB,inputs_map,seeds_map,List.all_map,Function.comp_def,typed]
  congr 1
  · congr 1
    apply all_congr_on
    intro u hu
    apply Bool.eq_iff_iff.mpr
    simpa only [decide_eq_true_eq] using use_incoming d unique support v ps.1 u (ps.2.1 u hu)
  · exact all_congr_on _ _ _ seeds

end DLDS.Flow.PastErasure
