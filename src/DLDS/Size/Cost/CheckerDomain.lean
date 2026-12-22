import DLDS.Flow.MixedDomain.Structural
import DLDS.Size.Cost.CheckerMetadata

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost DLDS.Size.VerifyCost DLDS.Flow.Certificate
namespace DLDS.Size.CheckerCost

def lengthRun : List α → Nat × Nat
  | [] => (0,8)
  | _::xs => let t := lengthRun xs; (t.1+1,8+8*(1+t.1.size)+t.2)

theorem length_result (xs : List α) : (lengthRun xs).1 = xs.length := by
  induction xs <;> simp [lengthRun, *]

theorem length_bound (xs : List α) : (lengthRun xs).2 ≤ 32*(xs.length+1)^2 := by
  induction xs with
  | nil => simp [lengthRun]
  | cons x xs ih =>
    have h := DLDS.Encoding.BitCost.Decode.size_self xs.length
    dsimp only [lengthRun]; rw [length_result]
    simp only [List.length_cons]; nlinarith

theorem size_successor (n : Nat) : (n+1).size ≤ n.size+1 := by
  apply Nat.size_le.mpr
  have h := Nat.lt_size_self n
  have positive : 0 < 2^n.size := by positivity
  rw [pow_succ]; omega

def levelRun (e : Deduction) : Bool × Nat :=
  let c := natRun e.START.LEVEL (e.END.LEVEL+1)
  (c.1,8+8*(1+e.END.LEVEL.size)+c.2)

theorem level_result (e : Deduction) : (levelRun e).1 = (e.START.LEVEL==e.END.LEVEL+1) := by
  simp [levelRun,natRun]

def endpointRun (d : Graph) (e : Deduction) : Bool × Nat :=
  let s := anyRun (fun v => vertexRun v e.START) d.NODES
  if s.1 then
    let t := anyRun (fun v => vertexRun v e.END) d.NODES
    (t.1,8+s.2+t.2)
  else (false,8+s.2)

theorem endpoint_result (d : Graph) (e : Deduction) :
    (endpointRun d e).1 = (d.NODES.contains e.START && d.NODES.contains e.END) := by
  have a (v : Vertex) : (anyRun (fun x => vertexRun x v) d.NODES).1 = d.NODES.contains v := by
    rw [any_result]; simp only [vertex_result]
    apply Bool.eq_iff_iff.mpr
    simp only [List.any_eq_true,decide_eq_true_eq,List.contains_iff_mem]
    aesop
  simp only [endpointRun,a]; split <;> simp_all

def predsRun (es : List Deduction) : List Vertex × Nat :=
  let m := mapRun (fun e : Deduction => (e.START,8)) es
  let d := dedupRun vertexRun m.1
  (d.1,8+m.2+d.2)

theorem preds_result (es : List Deduction) : (predsRun es).1 = (es.map Deduction.START).eraseDups := by
  simp [predsRun,map_result,dedup_result vertexRun (by intro a b; simpa using vertex_result a b)]

def pairInner (ps : List Vertex) (v ma : Vertex) : List (Vertex × Vertex) × Nat :=
  flatMapRun (fun mi : Vertex =>
    let c := formulaRun ma.FORMULA (mi.FORMULA >> v.FORMULA)
    (if c.1 then [(ma,mi)] else [],16+c.2)) ps

theorem pairInner_result (ps : List Vertex) (v ma : Vertex) :
    (pairInner ps v ma).1 = ps.filterMap (fun mi : Vertex =>
      if ma.FORMULA = (mi.FORMULA >> v.FORMULA) then some (ma,mi) else none) := by
  simp only [pairInner,flatMap_result,formula_result]
  induction ps with
  | nil => rfl
  | cons mi ps ih =>
    by_cases h : ma.FORMULA = (mi.FORMULA >> v.FORMULA)
    all_goals
      simpa [List.flatMap_cons,List.filterMap_cons,h] using
        congrArg (fun ts => (if ma.FORMULA = (mi.FORMULA >> v.FORMULA) then [(ma,mi)] else []) ++ ts) ih

def pairsRun (ps : List Vertex) (v : Vertex) := flatMapRun (pairInner ps v) ps

theorem pairs_result (d : Graph) (v : Vertex) :
    (pairsRun (predsOf d v) v).1 = elimPairsAt d v := by
  simp [pairsRun,flatMap_result,pairInner_result,elimPairsAt]

def shapeRun (es : List Deduction) (ps : List Vertex) (pairs : List (Vertex × Vertex))
    (v : Vertex) : Bool × Nat :=
  let i := match es,v.FORMULA with
    | [e],.implication _ b => let c := formulaRun e.START.FORMULA b; (c.1 && pairs.isEmpty,8+c.2)
    | _,_ => (false,8)
  let m := match v.FORMULA with
    | .implication _ b =>
      let n := lengthRun es
      let a := allRun (fun e : Deduction => formulaRun e.START.FORMULA b) es
      (pairs.isEmpty && decide (2≤n.1) && a.1,16+n.2+8*(3+n.1.size)+a.2)
    | _ => (false,8)
  ((!ps.isEmpty && !pairs.isEmpty) || i.1 || m.1,32+i.2+m.2)

theorem shape_result (d : Graph) (v : Vertex) :
    (shapeRun (Graph.neighborhood.incoming v d) (predsOf d v) (elimPairsAt d v) v).1 =
      DLDS.Flow.derivedShapeB d v := by
  simp only [shapeRun,DLDS.Flow.derivedShapeB]
  cases v.FORMULA <;> cases Graph.neighborhood.incoming v d with
  | nil => simp [length_result,all_result,formula_result]
  | cons e es => cases es <;> simp [length_result,all_result,formula_result]


def nodeRun (d : Graph) (v : Vertex) : Bool × Nat :=
  let i := incomingRun d v
  let o := outgoingRun v d.EDGES
  if !i.1.isEmpty && !o.1.isEmpty then
    let ps := predsRun i.1
    let pairs := pairsRun ps.1 v
    let s := shapeRun i.1 ps.1 pairs.1 v
    (s.1,16+i.2+o.2+ps.2+pairs.2+s.2)
  else (true,16+i.2+o.2)

theorem node_result (d : Graph) (v : Vertex) :
    (nodeRun d v).1 = if !(Graph.neighborhood.incoming v d).isEmpty && !(Graph.neighborhood.outgoing v d).isEmpty then
      nodeElimShapeWideB d v || nodeIntroShapeB d v || DLDS.Flow.OnGraph.multiIntroShapeB d v ||
        (v.HYPOTHESIS && DLDS.Flow.derivedShapeB d v) else true := by
  have pp : (predsRun (Graph.neighborhood.incoming v d)).1 = predsOf d v := by
    rw [preds_result,DLDS.Flow.Routes.incoming_eq_filter]; rfl
  simp only [nodeRun,incoming_result,outgoing_result,pp,pairs_result,shape_result,Graph.neighborhood.outgoing]
  split <;> simp_all [_root_.DLDS.Flow.shape_combinedRoutes]

def domainRun (d : Graph) : Bool × Nat :=
  let l := allRun levelRun d.EDGES
  if l.1 then
    let e := allRun (endpointRun d) d.EDGES
    if e.1 then
      let n := allRun (nodeRun d) d.NODES
      (n.1,16+l.2+e.2+n.2)
    else (false,16+l.2+e.2)
  else (false,8+l.2)

theorem domain_result (d : Graph) : (domainRun d).1 = _root_.DLDS.Flow.wellFormedB d := by
  simp only [domainRun,all_result,level_result,endpoint_result,node_result,_root_.DLDS.Flow.wellFormedB]
  split <;> simp_all
  split <;> simp_all

def predsBudget (K : Nat) := 16+16*K+(K+1)^2*(64*K+32)
def pairInnerBudget (K : Nat) := K*(128*(K+1)+32)+8
def pairsBudget (K : Nat) := K*(pairInnerBudget K+8*K+8)+8
def shapeBudget (K : Nat) := 128*(K+1)+32*(K+1)^2+K*(64*K+8)+64
def nodeBudget (K : Nat) := 16+2*lookupBudget K+predsBudget K+pairsBudget K+shapeBudget K
def domainBudget (K : Nat) :=
  40+K*(64*(K+1)+8)+K*(16+2*lookupBudget K)+K*(nodeBudget K+8)

theorem preds_bound (es : List Deduction) (K : Nat) (hn : es.length ≤ K)
    (he : ∀ e ∈ es, DLDS.Encoding.BitCost.Cost.vertex e.START ≤ K) : (predsRun es).2 ≤ predsBudget K := by
  have mc := map_bound (fun e : Deduction => (e.START,8)) es 8 (by simp)
  have dc := dedup_bound vertexRun (mapRun (fun e : Deduction => (e.START,8)) es).1 (64*K) (by
    intro a ha b hb
    rw [map_result] at ha hb
    obtain ⟨ea,hea,rfl⟩ := List.mem_map.mp ha
    obtain ⟨eb,heb,rfl⟩ := List.mem_map.mp hb
    have a := he ea hea; have b := he eb heb
    exact (vertex_bound ea.START eb.START).trans (by omega))
  have dl : (mapRun (fun e : Deduction => (e.START,8)) es).1.length ≤ K := by
    rw [map_result,List.length_map]; exact hn
  have db : (dedupRun vertexRun (mapRun (fun e : Deduction => (e.START,8)) es).1).2 ≤
      (K+1)^2*(64*K+32) := dc.trans (by gcongr)
  dsimp only [predsRun]; unfold predsBudget; omega

theorem pairInner_bound (ps : List Vertex) (v ma : Vertex) (K : Nat)
    (hn : ps.length ≤ K) (hp : ∀ x ∈ ps, DLDS.Encoding.BitCost.Cost.vertex x ≤ K)
    (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) (hm : DLDS.Encoding.BitCost.Cost.vertex ma ≤ K) :
    (pairInner ps v ma).2 ≤ pairInnerBudget K := by
  have eq (mi : Vertex) (hi : mi ∈ ps) :
      (formulaRun ma.FORMULA (mi.FORMULA >> v.FORMULA)).2 ≤ 128*(K+1) := by
    have hs := hp mi hi
    have c := formula_bound ma.FORMULA (mi.FORMULA >> v.FORMULA)
    simp only [DLDS.Encoding.BitCost.Cost.formula] at c
    unfold DLDS.Encoding.BitCost.Cost.vertex at hs hv hm; omega
  have h := flatMap_bound (fun mi : Vertex =>
    let c := formulaRun ma.FORMULA (mi.FORMULA >> v.FORMULA)
    (if c.1 then [(ma,mi)] else [],16+c.2)) ps (16+128*(K+1)) 1
    (by intro mi hi; dsimp only; have := eq mi hi; omega)
    (by intro mi hi; dsimp only; split <;> simp)
  apply h.trans
  unfold pairInnerBudget
  have he : 16+128*(K+1)+8*1+8=128*(K+1)+32 := by omega
  rw [he]; gcongr

theorem pairs_bound (ps : List Vertex) (v : Vertex) (K : Nat)
    (hn : ps.length ≤ K) (hp : ∀ x ∈ ps, DLDS.Encoding.BitCost.Cost.vertex x ≤ K) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) :
    (pairsRun ps v).2 ≤ pairsBudget K := by
  have h := flatMap_bound (pairInner ps v) ps (pairInnerBudget K) K
    (fun ma ha => pairInner_bound ps v ma K hn hp hv (hp ma ha))
    (by intro ma _; rw [pairInner_result]; exact (List.length_filterMap_le _ _).trans hn)
  apply h.trans; unfold pairsBudget; gcongr

theorem shape_bound (es : List Deduction) (ps : List Vertex) (pairs : List (Vertex × Vertex))
    (v : Vertex) (K : Nat) (hn : es.length ≤ K)
    (he : ∀ e ∈ es, DLDS.Encoding.BitCost.Cost.vertex e.START ≤ K) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) :
    (shapeRun es ps pairs v).2 ≤ shapeBudget K := by
  have lc : (lengthRun es).2 ≤ 32*(K+1)^2 := (length_bound es).trans (by gcongr)
  have sz : (lengthRun es).1.size ≤ K := by rw [length_result]; exact (DLDS.Encoding.BitCost.Decode.size_self _).trans hn
  cases hf : v.FORMULA with
  | atom s =>
    simp [shapeRun,hf,shapeBudget]
  | implication a b =>
    have fb : DLDS.Encoding.BitCost.Cost.formula b ≤ K := by simp only [DLDS.Encoding.BitCost.Cost.vertex,hf,DLDS.Encoding.BitCost.Cost.formula] at hv; omega
    have eq (e : Deduction) (ee : e ∈ es) : (formulaRun e.START.FORMULA b).2 ≤ 64*K := by
      have h := he e ee
      have c := formula_bound e.START.FORMULA b
      unfold DLDS.Encoding.BitCost.Cost.vertex at h; omega
    have ac := all_bound (fun e : Deduction => formulaRun e.START.FORMULA b) es (64*K) eq
    have ab : (allRun (fun e : Deduction => formulaRun e.START.FORMULA b) es).2 ≤ K*(64*K+8)+8 := by
      apply ac.trans; rw [Nat.add_comm 8 (64*K)]; gcongr
    cases es with
    | nil => simp [shapeRun,hf,lengthRun,allRun,shapeBudget]; omega
    | cons e es =>
      cases es with
      | nil =>
        have ec := eq e (by simp)
        dsimp only [shapeRun]; rw [hf]; dsimp only
        unfold shapeBudget; omega
      | cons f es =>
        dsimp only [shapeRun]; rw [hf]; dsimp only
        unfold shapeBudget; omega

theorem node_bound (d : Graph) (v : Vertex) (K : Nat)
    (hd : DLDS.Encoding.BitCost.Cost.graph d ≤ K) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) :
    (nodeRun d v).2 ≤ nodeBudget K := by
  have en := (graph_edges_length d).trans hd
  have ev (e : Deduction) (he : e ∈ d.EDGES) :
      DLDS.Encoding.BitCost.Cost.vertex e.START ≤ K ∧ DLDS.Encoding.BitCost.Cost.vertex e.END ≤ K := by
    have ec := (graph_edge_size d e he).trans hd
    unfold DLDS.Encoding.BitCost.Cost.deduction at ec; omega
  have ic := filter_bound (fun e => vertexRun e.END v) d.EDGES (64*K)
    (fun e he => (vertex_bound _ _).trans (by have := (ev e he).2; omega))
  have ib : (incomingRun d v).2 ≤ lookupBudget K := ic.trans (by unfold lookupBudget; gcongr)
  have ob : (outgoingRun v d.EDGES).2 ≤ lookupBudget K := by
    apply (outgoing_bound v d.EDGES K hv (fun e he => (ev e he).1)).trans
    unfold lookupBudget; rw [Nat.add_comm 8 (64*K)]; gcongr
  have inum : (incomingRun d v).1.length ≤ K := by
    rw [incoming_result,DLDS.Flow.Routes.incoming_eq_filter]
    exact (List.length_filter_le _ _).trans en
  have imem : ∀ e ∈ (incomingRun d v).1, DLDS.Encoding.BitCost.Cost.vertex e.START ≤ K := by
    intro e he; rw [incoming_result,DLDS.Flow.Routes.incoming_eq_filter] at he
    exact (ev e (List.mem_filter.mp he).1).1
  have pc := preds_bound (incomingRun d v).1 K inum imem
  have pn : (predsRun (incomingRun d v).1).1.length ≤ K := by
    rw [preds_result]
    exact (DLDS.Search.Circuit.eraseDups_length_le _).trans (by simpa using inum)
  have pm : ∀ x ∈ (predsRun (incomingRun d v).1).1, DLDS.Encoding.BitCost.Cost.vertex x ≤ K := by
    intro x hx; rw [preds_result,List.mem_eraseDups] at hx
    obtain ⟨e,he,rfl⟩ := List.mem_map.mp hx; exact imem e he
  have ec := pairs_bound (predsRun (incomingRun d v).1).1 v K pn pm hv
  have sc := shape_bound (incomingRun d v).1 (predsRun (incomingRun d v).1).1
    (pairsRun (predsRun (incomingRun d v).1).1 v).1 v K inum imem hv
  dsimp only [nodeRun]; split
  · dsimp only; unfold nodeBudget; omega
  · unfold nodeBudget; omega

theorem level_bound (e : Deduction) (K : Nat) (he : DLDS.Encoding.BitCost.Cost.deduction e ≤ K) :
    (levelRun e).2 ≤ 64*(K+1) := by
  have ss := size_successor e.END.LEVEL
  simp only [DLDS.Encoding.BitCost.Cost.deduction,DLDS.Encoding.BitCost.Cost.vertex,DLDS.Encoding.BitCost.Cost.numeral] at he
  dsimp only [levelRun,natRun]; omega

theorem endpoint_bound (d : Graph) (e : Deduction) (K : Nat)
    (hd : DLDS.Encoding.BitCost.Cost.graph d ≤ K) (he : DLDS.Encoding.BitCost.Cost.deduction e ≤ K) :
    (endpointRun d e).2 ≤ 8+2*lookupBudget K := by
  have n := (graph_nodes_length d).trans hd
  have s : DLDS.Encoding.BitCost.Cost.vertex e.START ≤ K := by unfold DLDS.Encoding.BitCost.Cost.deduction at he; omega
  have t : DLDS.Encoding.BitCost.Cost.vertex e.END ≤ K := by unfold DLDS.Encoding.BitCost.Cost.deduction at he; omega
  have aux (v : Vertex) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) :
      (anyRun (fun x => vertexRun x v) d.NODES).2 ≤ lookupBudget K := by
    apply (any_bound _ _ (64*K) (by
      intro x hx; have xs := (graph_node_size d x hx).trans hd
      exact (vertex_bound x v).trans (by omega))).trans
    unfold lookupBudget; rw [Nat.add_comm 8 (64*K)]; gcongr
  have sc := aux e.START s; have tc := aux e.END t
  dsimp only [endpointRun]; split <;> dsimp only <;> omega

theorem domain_bound (d : Graph) : (domainRun d).2 ≤ domainBudget (DLDS.Encoding.BitCost.Cost.graph d) := by
  let K := DLDS.Encoding.BitCost.Cost.graph d
  have en := graph_edges_length d
  have nn := graph_nodes_length d
  have lc := all_bound levelRun d.EDGES (64*(K+1)) (fun e he => level_bound e K (graph_edge_size d e he))
  have ec := all_bound (endpointRun d) d.EDGES (8+2*lookupBudget K)
    (fun e he => endpoint_bound d e K (by rfl) (graph_edge_size d e he))
  have nc := all_bound (nodeRun d) d.NODES (nodeBudget K)
    (fun v hv => node_bound d v K (by rfl) (graph_node_size d v hv))
  have lb : (allRun levelRun d.EDGES).2 ≤ K*(64*(K+1)+8)+8 := by
    apply lc.trans; rw [Nat.add_comm 8 (64*(K+1))]; gcongr
  have eb : (allRun (endpointRun d) d.EDGES).2 ≤ K*(16+2*lookupBudget K)+8 := by
    apply ec.trans; rw [show 8+(8+2*lookupBudget K)=16+2*lookupBudget K by omega]; gcongr
  have nb : (allRun (nodeRun d) d.NODES).2 ≤ K*(nodeBudget K+8)+8 := by
    apply nc.trans; rw [Nat.add_comm 8 (nodeBudget K)]; gcongr
  change (domainRun d).2 ≤ domainBudget K
  dsimp only [domainRun]; split
  · split <;> dsimp only <;> unfold domainBudget <;> omega
  · unfold domainBudget; omega

end DLDS.Size.CheckerCost

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost DLDS.Size.VerifyCost DLDS.Flow.Certificate
namespace DLDS.Size.CheckerCost


def checkerBudget (K : Nat) := 40+metadataBudget K+domainBudget K+localBudget K+rootsBudget K

theorem checkerBudget_expanded (K : Nat) : checkerBudget K =
    1024*K^10+3999776*K^9+48587264*K^8+260875776*K^7+807686400*K^6+
    1575540376*K^5+1980092960*K^4+1562856136*K^3+706733800*K^2+139835296*K+352 := by
  simp only [checkerBudget,metadataBudget,domainBudget,nodeBudget,predsBudget,pairsBudget,
    pairInnerBudget,shapeBudget,rootsBudget,localBudget,equationBudget,stepBudget,rawBudget,
    payloadBudget,rawCount,authorizationBudget,useBudget,seedBudget,productionBudget,trialBudget,
    crossBudget,normalBudget,lookupBudget]
  ring


theorem domainBudget_mono : Monotone domainBudget := by
  intro a b h
  simp only [domainBudget,nodeBudget,predsBudget,pairsBudget,pairInnerBudget,shapeBudget,lookupBudget]
  gcongr

theorem checkerBudget_mono : Monotone checkerBudget := by
  intro a b h
  unfold checkerBudget
  have hl := localBudget_mono h
  have hd := domainBudget_mono h
  have hm : metadataBudget a ≤ metadataBudget b := by unfold metadataBudget; gcongr
  have hr : rootsBudget a ≤ rootsBudget b := by unfold rootsBudget lookupBudget; gcongr
  omega


end DLDS.Size.CheckerCost

end
