import DLDS.Size.Cost.CheckerRecords
import DLDS.Size.Cost.VerifySetGuard

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost DLDS.Size.VerifyCost
namespace DLDS.Size.CheckerCost

def lookupRun (rs : _root_.DLDS.Flow.Routes.Rows) (v : Vertex) : List _root_.DLDS.Flow.Routes.Route × Nat :=
  match rs with
  | [] => ([],8)
  | (key,row)::tail =>
    let e := vertexRun key v
    if e.1 then (row,8+e.2)
    else let t := lookupRun tail v; (t.1,8+e.2+t.2)

theorem lookup_result (rs : _root_.DLDS.Flow.Routes.Rows) (v : Vertex) :
    (lookupRun rs v).1 = DLDS.Flow.Kernel.lookup rs v := by
  induction rs with
  | nil => rfl
  | cons e rs ih =>
    rcases e with ⟨key,row⟩
    simp only [lookupRun,vertex_result,DLDS.Flow.Kernel.lookup,_root_.DLDS.Flow.Routes.Rows.lookup?,List.find?_cons]
    by_cases h : key=v
    · simp [h]
    have hb : (key==v)=false := by simp [h]
    simp [h,hb,DLDS.Flow.Kernel.lookup,_root_.DLDS.Flow.Routes.Rows.lookup?] at ih ⊢
    exact ih

theorem lookup_bound (rs : _root_.DLDS.Flow.Routes.Rows) (v : Vertex) (K : Nat)
    (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) (hk : ∀ e ∈ rs, DLDS.Encoding.BitCost.Cost.vertex e.1 ≤ K) :
    (lookupRun rs v).2 ≤ rs.length*(64*K+8)+8 := by
  induction rs with
  | nil => simp [lookupRun]
  | cons e rs ih =>
    rcases e with ⟨key,row⟩
    have hkey := hk (key,row) (by simp)
    have hc := vertex_bound key v
    have ht := ih (fun x hx => hk x (by simp [hx]))
    dsimp only [lookupRun]; split <;> dsimp only
    all_goals simp only [List.length_cons]; nlinarith

def incomingRun (d : Graph) (v : Vertex) : List Deduction × Nat :=
  filterRun (fun e => vertexRun e.END v) d.EDGES

theorem incoming_result (d : Graph) (v : Vertex) : (incomingRun d v).1 = Graph.neighborhood.incoming v d := by
  simp [incomingRun,filter_result,vertex_result,DLDS.Flow.Routes.incoming_eq_filter]

def useRun (d : Graph) (v : Vertex) (u : Use Vertex) : Bool × Nat :=
  let es := incomingRun d v
  let b := anyRun (fun e => deductionRun (u.edge id v) e) es.1
  (b.1,8+es.2+b.2)

theorem use_result (d : Graph) (v : Vertex) (u : Use Vertex) :
    (useRun d v u).1 = decide (u.edge id v ∈ Graph.neighborhood.incoming v d) := by
  simp only [useRun,any_result,incoming_result,deduction_result]
  apply Bool.eq_iff_iff.mpr
  simp only [List.any_eq_true,decide_eq_true_eq]
  aesop

def seedRun (d : Graph) (v : Vertex) : Seed Vertex → Bool × Nat
  | .plain => (true,8)
  | .addressed start word =>
    let m := anyRun (fun a => ancestorRun (Ancestral.path start v word) a) d.PATHS
    (m.1,8+m.2)

theorem seed_result (d : Graph) (v : Vertex) (s : Seed Vertex) :
    (seedRun d v s).1 = DLDS.Flow.ProductionRows.seedBoundB d v s := by
  cases s <;> simp [seedRun,DLDS.Flow.ProductionRows.seedBoundB,any_result,ancestor_result,List.contains_eq_any_beq,eq_comm]
  apply Bool.eq_iff_iff.mpr
  simp only [List.any_eq_true,decide_eq_true_eq]
  aesop

def typedRun (v : Vertex) : DLDS.Flow.ProductionRows.Production → Bool × Nat
  | .hyp _ => (v.HYPOTHESIS,8)
  | .intro a u _ => let e := formulaRun v.FORMULA (a >> u.port.FORMULA); (e.1,8+e.2)
  | .elim ma mi _ => let e := formulaRun ma.port.FORMULA (mi.port.FORMULA >> v.FORMULA); (e.1,8+e.2)

theorem typed_result (v : Vertex) (p : DLDS.Flow.ProductionRows.Production) :
    (typedRun v p).1 = DLDS.Flow.ProductionRows.typedB v p := by
  cases p <;> simp [typedRun,DLDS.Flow.ProductionRows.typedB,formula_result]

/-- The equivalent source implementation evaluates the three authorization blocks eagerly, retaining short circuiting within each list traversal. -/
def authorizationRun (d : Graph) (v : Vertex) (p : DLDS.Flow.ProductionRows.Production) : Bool × Nat :=
  let t := typedRun v p
  let i := allRun (useRun d v) p.inputs
  let s := allRun (seedRun d v) p.seeds
  (t.1 && i.1 && s.1,16+t.2+i.2+s.2)

theorem authorization_result (d : Graph) (v : Vertex) (p : DLDS.Flow.ProductionRows.Production) :
    (authorizationRun d v p).1 = DLDS.Flow.ProductionRows.authorizedB d v p := by
  simp [authorizationRun,DLDS.Flow.ProductionRows.authorizedB,typed_result,all_result,use_result,seed_result]

theorem graph_edge_size (d : Graph) (e : Deduction) (he : e ∈ d.EDGES) :
    DLDS.Encoding.BitCost.Cost.deduction e ≤ DLDS.Encoding.BitCost.Cost.graph d := by
  have := member_cost DLDS.Encoding.BitCost.Cost.deduction d.EDGES e he
  unfold DLDS.Encoding.BitCost.Cost.graph; omega

theorem graph_path_size (d : Graph) (a : Ancestral) (ha : a ∈ d.PATHS) :
    DLDS.Encoding.BitCost.Cost.ancestor a ≤ DLDS.Encoding.BitCost.Cost.graph d := by
  have := member_cost DLDS.Encoding.BitCost.Cost.ancestor d.PATHS a ha
  unfold DLDS.Encoding.BitCost.Cost.graph; omega

theorem graph_node_size (d : Graph) (v : Vertex) (hv : v ∈ d.NODES) :
    DLDS.Encoding.BitCost.Cost.vertex v ≤ DLDS.Encoding.BitCost.Cost.graph d := by
  have := member_cost DLDS.Encoding.BitCost.Cost.vertex d.NODES v hv
  unfold DLDS.Encoding.BitCost.Cost.graph; omega

theorem graph_edges_length (d : Graph) : d.EDGES.length ≤ DLDS.Encoding.BitCost.Cost.graph d := by
  have := list_count DLDS.Encoding.BitCost.Cost.deduction deduction_positive d.EDGES
  unfold DLDS.Encoding.BitCost.Cost.graph DLDS.Encoding.BitCost.Cost.list; omega

theorem ancestor_positive (a : Ancestral) : 1 ≤ DLDS.Encoding.BitCost.Cost.ancestor a := by
  unfold DLDS.Encoding.BitCost.Cost.ancestor DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral; omega

theorem graph_paths_length (d : Graph) : d.PATHS.length ≤ DLDS.Encoding.BitCost.Cost.graph d := by
  have := list_count DLDS.Encoding.BitCost.Cost.ancestor ancestor_positive d.PATHS
  unfold DLDS.Encoding.BitCost.Cost.graph DLDS.Encoding.BitCost.Cost.list; omega

theorem graph_nodes_length (d : Graph) : d.NODES.length ≤ DLDS.Encoding.BitCost.Cost.graph d := by
  have := list_count DLDS.Encoding.BitCost.Cost.vertex vertex_positive d.NODES
  unfold DLDS.Encoding.BitCost.Cost.graph DLDS.Encoding.BitCost.Cost.list; omega

def useBudget (K : Nat) := 24+K*(256*K+16)
def seedBudget (K : Nat) := 16+K*(192*K+8)
def authorizationBudget (K : Nat) :=
  160*(K+1)+2*(useBudget K+8)+K*(seedBudget K+8)

theorem use_bound (d : Graph) (v : Vertex) (u : Use Vertex) (K : Nat)
    (hd : DLDS.Encoding.BitCost.Cost.graph d ≤ K) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) (hu : DLDS.Encoding.BitCost.Cost.use u ≤ K) :
    (useRun d v u).2 ≤ useBudget K := by
  have ne := (graph_edges_length d).trans hd
  have ic := filter_bound (fun e => vertexRun e.END v) d.EDGES (64*K) (by
    intro e he; have es := (graph_edge_size d e he).trans hd
    have ve : DLDS.Encoding.BitCost.Cost.vertex e.END ≤ K := by unfold DLDS.Encoding.BitCost.Cost.deduction at es; omega
    exact (vertex_bound e.END v).trans (by omega))
  have il : (incomingRun d v).1.length ≤ K := by
    unfold incomingRun; rw [filter_result]; exact (List.length_filter_le _ _).trans ne
  have mc := any_bound (fun e => deductionRun (u.edge id v) e) (incomingRun d v).1 (192*K) (by
    intro e he
    rw [incoming_result,DLDS.Flow.Routes.incoming_eq_filter] at he
    have es := (graph_edge_size d e (List.mem_filter.mp he).1).trans hd
    have us : DLDS.Encoding.BitCost.Cost.deduction (u.edge id v) ≤ 2*K := by
      dsimp [DLDS.Encoding.BitCost.Cost.deduction,Use.edge]; unfold DLDS.Encoding.BitCost.Cost.use at hu; omega
    exact (deduction_bound _ e).trans (by omega))
  have ib : (incomingRun d v).2 ≤ K*(64*K+8)+8 := ic.trans (by gcongr)
  rw [Nat.add_comm 8 (192*K)] at mc
  have mb : (anyRun (fun e => deductionRun (u.edge id v) e) (incomingRun d v).1).2 ≤
      K*(192*K+8)+8 := mc.trans (by gcongr)
  dsimp only [useRun]; unfold useBudget; nlinarith

theorem seed_bound (d : Graph) (v : Vertex) (s : Seed Vertex) (K : Nat)
    (hd : DLDS.Encoding.BitCost.Cost.graph d ≤ K) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) (hs : DLDS.Encoding.BitCost.Cost.seed s ≤ K) :
    (seedRun d v s).2 ≤ seedBudget K := by
  cases s with
  | plain => simp [seedRun,seedBudget]; omega
  | addressed start word =>
    have n := (graph_paths_length d).trans hd
    have c := any_bound (fun a => ancestorRun (Ancestral.path start v word) a) d.PATHS (192*K) (by
      intro a ha; have as := (graph_path_size d a ha).trans hd
      have ps : DLDS.Encoding.BitCost.Cost.ancestor (Ancestral.path start v word) ≤ 2*K := by
        dsimp [DLDS.Encoding.BitCost.Cost.ancestor]; dsimp [DLDS.Encoding.BitCost.Cost.seed] at hs; omega
      exact (ancestor_bound _ a).trans (by omega))
    rw [Nat.add_comm 8 (192*K)] at c
    have cb : (anyRun (fun a => ancestorRun (Ancestral.path start v word) a) d.PATHS).2 ≤
        K*(192*K+8)+8 := c.trans (by gcongr)
    dsimp only [seedRun]; unfold seedBudget; omega

theorem rule_input_size (p : DLDS.Flow.ProductionRows.Production) (u : Use Vertex) (hu : u ∈ p.inputs) :
    DLDS.Encoding.BitCost.Cost.use u ≤ DLDS.Encoding.BitCost.Cost.rule p := by
  cases p <;> simp only [Rule.inputs,List.mem_cons,List.not_mem_nil,or_false] at hu
  · subst u; simp only [DLDS.Encoding.BitCost.Cost.rule]; omega
  · rcases hu with rfl | rfl <;> simp only [DLDS.Encoding.BitCost.Cost.rule] <;> omega

theorem rule_seed_size (p : DLDS.Flow.ProductionRows.Production) (s : Seed Vertex) (hs : s ∈ p.seeds) :
    DLDS.Encoding.BitCost.Cost.seed s ≤ DLDS.Encoding.BitCost.Cost.rule p := by
  have h := member_cost DLDS.Encoding.BitCost.Cost.seed p.seeds s hs
  cases p <;> simp only [Rule.seeds,DLDS.Encoding.BitCost.Cost.rule] at * <;> omega

theorem typed_bound (v : Vertex) (p : DLDS.Flow.ProductionRows.Production) (K : Nat)
    (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) (hp : DLDS.Encoding.BitCost.Cost.rule p ≤ K) :
    (typedRun v p).2 ≤ 128*(K+1) := by
  cases p with
  | hyp ss => simp [typedRun]; omega
  | intro a u ss =>
    have h := formula_bound v.FORMULA (a >> u.port.FORMULA)
    dsimp only [typedRun]
    simp only [DLDS.Encoding.BitCost.Cost.formula] at h
    unfold DLDS.Encoding.BitCost.Cost.vertex at hv
    simp only [DLDS.Encoding.BitCost.Cost.rule,DLDS.Encoding.BitCost.Cost.use,DLDS.Encoding.BitCost.Cost.vertex] at hp
    omega
  | elim ma mi ss =>
    have h := formula_bound ma.port.FORMULA (mi.port.FORMULA >> v.FORMULA)
    dsimp only [typedRun]
    simp only [DLDS.Encoding.BitCost.Cost.formula] at h
    unfold DLDS.Encoding.BitCost.Cost.vertex at hv
    simp only [DLDS.Encoding.BitCost.Cost.rule,DLDS.Encoding.BitCost.Cost.use,DLDS.Encoding.BitCost.Cost.vertex] at hp
    omega

theorem authorization_bound (d : Graph) (v : Vertex) (p : DLDS.Flow.ProductionRows.Production) (K : Nat)
    (hd : DLDS.Encoding.BitCost.Cost.graph d ≤ K) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) (hp : DLDS.Encoding.BitCost.Cost.rule p ≤ K) :
    (authorizationRun d v p).2 ≤ authorizationBudget K := by
  have tc := typed_bound v p K hv hp
  have ic := all_bound (useRun d v) p.inputs (useBudget K)
    (fun u hu => use_bound d v u K hd hv ((rule_input_size p u hu).trans hp))
  have sc := all_bound (seedRun d v) p.seeds (seedBudget K)
    (fun s hs => seed_bound d v s K hd hv ((rule_seed_size p s hs).trans hp))
  have il : p.inputs.length ≤ 2 := by cases p <;> simp [Rule.inputs]
  have sl := (DLDS.Size.VerifyCost.rule_seeds p).trans hp
  rw [Nat.add_comm 8 (useBudget K)] at ic
  rw [Nat.add_comm 8 (seedBudget K)] at sc
  have ib : (allRun (useRun d v) p.inputs).2 ≤ 2*(useBudget K+8)+8 := ic.trans (by gcongr)
  have sb : (allRun (seedRun d v) p.seeds).2 ≤ K*(seedBudget K+8)+8 := sc.trans (by gcongr)
  dsimp only [authorizationRun]
  unfold authorizationBudget
  omega

end DLDS.Size.CheckerCost
