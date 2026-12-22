import DLDS.Search.BinarySelector


namespace DLDS.Search.RouteTests

open DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.Certificate
open DLDS.Flow.ProductionRows (kernel authorizedB Selected mem_step_iff)
open DLDS.Flow.ProductionValidity (ExtraProductionRoute MissingProductionRoute)
open DLDS.Flow.Positions (check rootDischargeAtProfileB rootDischargeAt_iff)
open DLDS.Search.LocalTests (depBit)
open DLDS.Flow.Routes (mem_mergeDependencies mem_depRemove)
open DLDS.Flow.FlowBranchingGridBridge (normalizeDep_eq_of_membership)

/-- Indices of a production-table entry, its two premise routes and an output word. -/
structure Origin where
  mk ::
  /-- Index of the production-table entry. -/
  entry : Nat
  /-- Stored route index for the major or only premise. -/
  major : Nat
  /-- Stored route index for the minor premise of an elimination. -/
  minor : Nat
  /-- Position of the output among the entry’s seeds or continuations. -/
  word : Nat

/-- Outputs for a fixed production and fixed premise indices, in seed or continuation order. -/
def outputs (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex) (a b : Nat) :
    Rule Vertex → List _root_.DLDS.Flow.Routes.Route
  | .hyp seeds => seeds.map fun seed => (DLDS.Flow.normalizeDep [v.FORMULA], seed.word)
  | .intro f u seeds =>
    match (prior u.port)[a]? with
    | none => []
    | some r => match cross u r with
      | none => []
      | some t => (continuations (u.colour == 0) t seeds).map fun w => (depRemove r.1 f, w)
  | .elim u z seeds =>
    match (prior u.port)[a]?, (prior z.port)[b]? with
    | some l, some r => match cross u l with
      | some t => if cross z r = some t then
          (continuations (u.colour == 0 && z.colour == 0) t seeds).map fun w =>
            (mergeDependencies r.1 l.1, w)
        else []
      | none => []
    | _, _ => []

/-- Looks up the selected word of an authorized entry at the specified vertex. -/
def produced (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) (v : Vertex) (o : Origin) : Option _root_.DLDS.Flow.Routes.Route :=
  match productionList[o.entry]? with
  | some (u,p) => if u == v && authorizedB c.graph v p then
      (outputs (_root_.DLDS.Flow.Certificate.row c) v o.major o.minor p)[o.word]? else none
  | none => none

/-- Successful lookup identifies the entry at the vertex, its authorization and its indexed output. -/
theorem produced_iff (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) (v : Vertex) (o : Origin) (r : _root_.DLDS.Flow.Routes.Route) :
    produced productionList c v o = some r ↔ ∃ p, productionList[o.entry]? = some (v,p) ∧
      authorizedB c.graph v p = true ∧ (outputs (_root_.DLDS.Flow.Certificate.row c) v o.major o.minor p)[o.word]? = some r := by
  unfold produced
  cases he : productionList[o.entry]? with
  | none => simp
  | some e =>
    obtain ⟨u,p⟩ := e
    by_cases eq : u = v
    · subst u
      by_cases ha : authorizedB c.graph v p = true <;> simp [ha]
    · simp [eq]

/-- Enumerates legal premise indices, choosing zero for each unused premise coordinate. -/
def premiseIndices (c : _root_.DLDS.Flow.Certificate) : Rule Vertex → List Nat × List Nat
  | .hyp _ => ([0],[0])
  | .intro _ u _ => (List.range (_root_.DLDS.Flow.Certificate.row c u.port).length,[0])
  | .elim u z _ => (List.range (_root_.DLDS.Flow.Certificate.row c u.port).length,List.range (_root_.DLDS.Flow.Certificate.row c z.port).length)

/-- Enumerates entries at the vertex, their canonical premise indices, and every available word index. -/
def origins (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) (v : Vertex) : List Origin :=
  (List.range productionList.length).flatMap fun i =>
    match productionList[i]? with
    | some (u,p) => if u == v then
        (premiseIndices c p).1.flatMap fun a => (premiseIndices c p).2.flatMap fun b =>
          (List.range (outputs (_root_.DLDS.Flow.Certificate.row c) v a b p).length).map fun j => ⟨i,a,b,j⟩
      else []
    | none => []

/-- An indexed word with admissible premise indices occurs in the finite origin list. -/
theorem origin_mem {productionList : _root_.DLDS.Flow.ProductionList} {c : _root_.DLDS.Flow.Certificate} {v : Vertex} {p : Rule Vertex}
    {i a b j : Nat} (entry : productionList[i]? = some (v,p)) (ha : a ∈ (premiseIndices c p).1)
    (hb : b ∈ (premiseIndices c p).2) (hj : j < (outputs (_root_.DLDS.Flow.Certificate.row c) v a b p).length) :
    (⟨i,a,b,j⟩ : Origin) ∈ origins productionList c v := by
  obtain ⟨hi,_⟩ := List.getElem?_eq_some_iff.mp entry
  apply List.mem_flatMap.mpr
  refine ⟨i, List.mem_range.mpr hi, ?_⟩
  simp only [entry, beq_self_eq_true, if_true]
  exact List.mem_flatMap.mpr ⟨a,ha,List.mem_flatMap.mpr ⟨b,hb,List.mem_map.mpr ⟨j,List.mem_range.mpr hj,rfl⟩⟩⟩


/-- Every word of an authorized entry at valid premise indices has an enumerated origin. -/
theorem origin_of_output {productionList : _root_.DLDS.Flow.ProductionList} {c : _root_.DLDS.Flow.Certificate} {v : Vertex} {p : Rule Vertex}
    (sel : Selected productionList c.graph v p) {a b : Nat} {r : _root_.DLDS.Flow.Routes.Route}
    (ha : a ∈ (premiseIndices c p).1) (hb : b ∈ (premiseIndices c p).2)
    (hr : r ∈ outputs (_root_.DLDS.Flow.Certificate.row c) v a b p) :
    ∃ o ∈ origins productionList c v, produced productionList c v o = some r := by
  obtain ⟨i,hi⟩ := List.mem_iff_getElem?.mp sel.1
  obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp hr
  exact ⟨⟨i,a,b,j⟩, origin_mem hi ha hb (List.getElem?_eq_some_iff.mp hj).1,
    (produced_iff ..).mpr ⟨p,hi,sel.2,hj⟩⟩

/-- An expected route admits a witness in the finite origin list. -/
theorem expected_has_origin {productionList : _root_.DLDS.Flow.ProductionList} {c : _root_.DLDS.Flow.Certificate} {v : Vertex} {r : _root_.DLDS.Flow.Routes.Route}
    (h : r ∈ _root_.DLDS.Flow.Certificate.expectedRow (kernel productionList) c v) :
    ∃ o ∈ origins productionList c v, produced productionList c v o = some r := by
  cases (mem_step_iff productionList c.graph (_root_.DLDS.Flow.Certificate.row c) v r).mp h with
  | hyp sel member =>
    exact origin_of_output sel (a := 0) (b := 0) (by simp [premiseIndices]) (by simp [premiseIndices])
      (List.mem_map.mpr ⟨_,member,rfl⟩)
  | intro sel member crossing word =>
    obtain ⟨a,ha⟩ := List.mem_iff_getElem?.mp member
    apply origin_of_output sel (a := a) (b := 0)
    · exact List.mem_range.mpr (List.getElem?_eq_some_iff.mp ha).1
    · simp [premiseIndices]
    · simp only [outputs,ha,crossing]
      exact List.mem_map.mpr ⟨_,word,rfl⟩
  | elim sel left right majorCross minorCross word =>
    obtain ⟨a,ha⟩ := List.mem_iff_getElem?.mp left
    obtain ⟨b,hb⟩ := List.mem_iff_getElem?.mp right
    apply origin_of_output sel (a := a) (b := b)
    · exact List.mem_range.mpr (List.getElem?_eq_some_iff.mp ha).1
    · exact List.mem_range.mpr (List.getElem?_eq_some_iff.mp hb).1
    · simp only [outputs,ha,hb,majorCross,minorCross]
      exact List.mem_map.mpr ⟨_,word,rfl⟩

/-- A successful origin produces a member of the expected row, even when unused indices are nonzero. -/
theorem produced_mem_expected {productionList : _root_.DLDS.Flow.ProductionList} {c : _root_.DLDS.Flow.Certificate} {v : Vertex}
    {o : Origin} {r : _root_.DLDS.Flow.Routes.Route} (h : produced productionList c v o = some r) :
    r ∈ _root_.DLDS.Flow.Certificate.expectedRow (kernel productionList) c v := by
  obtain ⟨p,entry,allowed,hw⟩ := (produced_iff ..).mp h
  have sel : Selected productionList c.graph v p := ⟨List.mem_iff_getElem?.mpr ⟨_,entry⟩, allowed⟩
  have mem := List.mem_iff_getElem?.mpr ⟨_,hw⟩
  apply (mem_step_iff productionList c.graph (_root_.DLDS.Flow.Certificate.row c) v r).mpr
  cases p with
  | hyp seeds =>
    obtain ⟨s,hs,rfl⟩ := List.mem_map.mp mem
    exact .hyp sel hs
  | intro f u seeds =>
    cases ha : (_root_.DLDS.Flow.Certificate.row c u.port)[o.major]? with
    | none => simp [outputs,ha] at mem
    | some x =>
      cases hc : cross u x with
      | none => simp [outputs,ha,hc] at mem
      | some t =>
        simp only [outputs,ha,hc] at mem
        obtain ⟨w,hword,rfl⟩ := List.mem_map.mp mem
        exact .intro sel (List.mem_iff_getElem?.mpr ⟨_,ha⟩) hc hword
  | elim u z seeds =>
    cases ha : (_root_.DLDS.Flow.Certificate.row c u.port)[o.major]? <;> cases hb : (_root_.DLDS.Flow.Certificate.row c z.port)[o.minor]? <;>
      simp only [outputs,ha,hb] at mem
    all_goals try contradiction
    rename_i x y
    cases hc : cross u x with
    | none => simp [hc] at mem
    | some t =>
      by_cases hz : cross z y = some t
      · simp only [hc,hz] at mem
        obtain ⟨w,hword,rfl⟩ := List.mem_map.mp mem
        exact .elim sel (List.mem_iff_getElem?.mpr ⟨_,ha⟩) (List.mem_iff_getElem?.mpr ⟨_,hb⟩) hc hz hword
      · simp [hc,hz] at mem

/-- Expected row membership is exactly production by some indexed origin. -/
theorem mem_expected_iff (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) :
    r ∈ _root_.DLDS.Flow.Certificate.expectedRow (kernel productionList) c v ↔ ∃ o, produced productionList c v o = some r :=
  ⟨fun h => let ⟨o,_,ho⟩ := expected_has_origin h; ⟨o,ho⟩, fun ⟨_,ho⟩ => produced_mem_expected ho⟩


/-- Checks an in-range stored route against its supplied origin; an absent slot passes. -/
def sourceTest (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) (source : Vertex → Nat → Origin)
    (v : Vertex) (a : Nat) : Bool :=
  match (_root_.DLDS.Flow.Certificate.row c v)[a]? with
  | none => true
  | some r => decide (produced productionList c v (source v a) = some r)

/-- Checks that a successful origin has its produced route at the designated stored index. -/
def targetTest (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) (target : Vertex → Origin → Nat)
    (v : Vertex) (o : Origin) : Bool :=
  match produced productionList c v o with
  | none => true
  | some r => decide ((_root_.DLDS.Flow.Certificate.row c v)[target v o]? = some r)

/-- Absence of extra routes is equivalent to witnessing every occupied slot by a source origin. -/
theorem no_extra_iff (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) (v : Vertex) :
    ¬ ExtraProductionRoute productionList c v ↔ ∃ source, ∀ a < (_root_.DLDS.Flow.Certificate.row c v).length,
      sourceTest productionList c source v a = true := by
  classical
  constructor
  · intro none
    have witness : ∀ a : Nat, ∃ o, ∀ r, (_root_.DLDS.Flow.Certificate.row c v)[a]? = some r → produced productionList c v o = some r := by
      intro a
      cases h : (_root_.DLDS.Flow.Certificate.row c v)[a]? with
      | none => exact ⟨⟨0,0,0,0⟩,by simp⟩
      | some r =>
        have he : r ∈ _root_.DLDS.Flow.Certificate.expectedRow (kernel productionList) c v := by
          by_contra miss
          exact none ⟨r,List.mem_iff_getElem?.mpr ⟨a,h⟩,miss⟩
        obtain ⟨o,ho⟩ := (mem_expected_iff ..).mp he
        exact ⟨o,by simpa using ho⟩
    choose f hf using witness
    refine ⟨fun _ => f, fun a ha => ?_⟩
    have slot := List.getElem?_eq_getElem ha
    simp [sourceTest,slot,hf a _ slot]
  · rintro ⟨f,allPass⟩ ⟨r,mem,absent⟩
    obtain ⟨a,h⟩ := List.mem_iff_getElem?.mp mem
    have ok := allPass a (List.getElem?_eq_some_iff.mp h).1
    exact absent (produced_mem_expected (by simpa [sourceTest,h] using ok))

/-- Absence of missing routes is equivalent to assigning a stored slot to each successful enumerated origin. -/
theorem no_missing_iff (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) (v : Vertex) :
    ¬ MissingProductionRoute productionList c v ↔ ∃ target, ∀ o ∈ origins productionList c v,
      targetTest productionList c target v o = true := by
  classical
  constructor
  · intro none
    have witness : ∀ o : Origin, ∃ a : Nat, ∀ r, produced productionList c v o = some r → (_root_.DLDS.Flow.Certificate.row c v)[a]? = some r := by
      intro o
      cases h : produced productionList c v o with
      | none => exact ⟨0,by simp⟩
      | some r =>
        have mem : r ∈ _root_.DLDS.Flow.Certificate.row c v := by
          by_contra miss
          exact none ⟨r,produced_mem_expected h,miss⟩
        obtain ⟨a,ha⟩ := List.mem_iff_getElem?.mp mem
        exact ⟨a,by simpa using ha⟩
    choose f hf using witness
    refine ⟨fun _ => f, fun o _ => ?_⟩
    cases ho : produced productionList c v o with
    | none => simp [targetTest,ho]
    | some r => simp [targetTest,ho,hf o r ho]
  · rintro ⟨f,allPass⟩ ⟨r,mem,absent⟩
    obtain ⟨o,listed,ho⟩ := expected_has_origin mem
    exact absent (List.mem_iff_getElem?.mpr ⟨f v o, by simpa [targetTest,ho] using allPass o listed⟩)

/-- With the graph fixed, only the indexed premise routes of the selected rule can affect its produced route. -/
theorem produced_congr (productionList : _root_.DLDS.Flow.ProductionList) (c c' : _root_.DLDS.Flow.Certificate) (v : Vertex) (o : Origin)
    (graph : c.graph = c'.graph)
    (reads : ∀ u p, productionList[o.entry]? = some (u,p) → match p with
      | .hyp _ => True
      | .intro _ a _ => (_root_.DLDS.Flow.Certificate.row c a.port)[o.major]? = (_root_.DLDS.Flow.Certificate.row c' a.port)[o.major]?
      | .elim a b _ => (_root_.DLDS.Flow.Certificate.row c a.port)[o.major]? = (_root_.DLDS.Flow.Certificate.row c' a.port)[o.major]? ∧
          (_root_.DLDS.Flow.Certificate.row c b.port)[o.minor]? = (_root_.DLDS.Flow.Certificate.row c' b.port)[o.minor]?) :
    produced productionList c v o = produced productionList c' v o := by
  unfold produced
  cases he : productionList[o.entry]? with
  | none => rfl
  | some e =>
    obtain ⟨u,p⟩ := e
    have eq := reads u p he
    cases p with
    | hyp => simp only [graph,outputs]
    | intro => simp only [graph,outputs,eq]
    | elim => simp only [graph,outputs,eq.1,eq.2]


/-- Equality with dependency union is exactly canonical form and pointwise disjunction. -/
theorem eq_merge_iff_bits (ds minor major : Dep) :
    ds = mergeDependencies minor major ↔ CanonicalDep ds ∧
      ∀ H, depBit H ds = (depBit H minor || depBit H major) := by
  constructor
  · rintro rfl
    exact ⟨mergeDependencies_canonical .., fun H => by simp only [depBit, ← Bool.decide_or,_root_.DLDS.Flow.Routes.mem_mergeDependencies]⟩
  · rintro ⟨can,bits⟩
    apply normalizeDep_eq_of_membership can (mergeDependencies_canonical ..)
    intro H
    simpa only [depBit,← Bool.decide_or,decide_eq_decide,_root_.DLDS.Flow.Routes.mem_mergeDependencies] using bits H

/-- Indexing a list that pairs every word with one dependency list fixes both projections of the route. -/
theorem indexed_pair (ds : Dep) (ws : List ColourPath) (i : Nat) (r : _root_.DLDS.Flow.Routes.Route) :
    (ws.map (fun w => (ds,w)))[i]? = some r ↔ ws[i]? = some r.2 ∧ r.1 = ds := by
  obtain ⟨x,y⟩ := r
  rw [List.getElem?_map]
  cases h : ws[i]? <;> simp [eq_comm,and_comm]


/-- An elimination source test checks authorization, the two indexed routes, their common tail and selected continuation, and the canonical union bits. -/
theorem sourceTest_elim_iff (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) (source : Vertex → Nat → Origin)
    (v : Vertex) (a : Nat) (r : _root_.DLDS.Flow.Routes.Route) (u z : Use Vertex) (seeds : List (Seed Vertex))
    (hr : (_root_.DLDS.Flow.Certificate.row c v)[a]? = some r)
    (he : productionList[(source v a).entry]? = some (v,.elim u z seeds)) :
    sourceTest productionList c source v a = true ↔ authorizedB c.graph v (.elim u z seeds) = true ∧
      ∃ x y t, (_root_.DLDS.Flow.Certificate.row c u.port)[(source v a).major]? = some x ∧
      (_root_.DLDS.Flow.Certificate.row c z.port)[(source v a).minor]? = some y ∧ cross u x = some t ∧ cross z y = some t ∧
      (continuations (u.colour == 0 && z.colour == 0) t seeds)[(source v a).word]? = some r.2 ∧
      CanonicalDep r.1 ∧ ∀ H, depBit H r.1 = (depBit H y.1 || depBit H x.1) := by
  by_cases auth : authorizedB c.graph v (.elim u z seeds) = true
  · cases hx : (_root_.DLDS.Flow.Certificate.row c u.port)[(source v a).major]? with
    | none => simp [sourceTest,produced,hr,he,auth,outputs,hx]
    | some x =>
      cases hy : (_root_.DLDS.Flow.Certificate.row c z.port)[(source v a).minor]? with
      | none => simp [sourceTest,produced,hr,he,auth,outputs,hx,hy]
      | some y =>
        cases ht : cross u x with
        | none => simp [sourceTest,produced,hr,he,auth,outputs,hx,hy,ht]
        | some t =>
          by_cases hz : cross z y = some t <;>
            simp [sourceTest,produced,hr,he,auth,outputs,hx,hy,ht,hz, -List.getElem?_map,indexed_pair,eq_merge_iff_bits]
  · simp [sourceTest,produced,hr,he,auth]

open DLDS.Flow.Semantic
open DLDS.Flow.Certificate (Accepted)

/-- Lists the three metadata checks, one source test per stored route, one target test per enumerated origin and one discharge check per terminal vertex. -/
def routeTests (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate)
    (source : Vertex → Nat → Origin) (target : Vertex → Origin → Nat) : List Bool :=
  [check (kernel productionList) d c .graphIdentity, check (kernel productionList) d c .rowKeyOrder,
    check (kernel productionList) d c .structuralDomain] ++
  (d.NODES.flatMap fun v => (List.range (_root_.DLDS.Flow.Certificate.row c v).length).map (sourceTest productionList c source v)) ++
  (d.NODES.flatMap fun v => (origins productionList c v).map (targetTest productionList c target v)) ++
  ((d.NODES.filter fun v => (Graph.neighborhood.outgoing v d).isEmpty).map (_root_.DLDS.Flow.Positions.rootDischargeAtProfileB c))

/-- Counts all tests, retaining the multiplicities of listed vertices, stored slots and enumerated origins. -/
theorem route_tests_length (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate)
    (source : Vertex → Nat → Origin) (target : Vertex → Origin → Nat) :
    (routeTests d productionList c source target).length =
      3 + (d.NODES.map fun v => (_root_.DLDS.Flow.Certificate.row c v).length).sum +
      (d.NODES.map fun v => (origins productionList c v).length).sum +
      (d.NODES.filter fun v => (Graph.neighborhood.outgoing v d).isEmpty).length := by
  simp [routeTests, List.length_flatMap]
  omega

/-- Passing a fixed pair of maps checks graph and row metadata, both families of route lookups and every terminal row. -/
theorem route_tests_pass_iff (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate)
    (source : Vertex → Nat → Origin) (target : Vertex → Origin → Nat) :
    (∀ t ∈ routeTests d productionList c source target, t = true) ↔
      _root_.DLDS.Flow.Certificate.Formed d c ∧ _root_.DLDS.Flow.wellFormedB d = true ∧
      (∀ v ∈ d.NODES, ∀ a < (_root_.DLDS.Flow.Certificate.row c v).length, sourceTest productionList c source v a = true) ∧
      (∀ v ∈ d.NODES, ∀ o ∈ origins productionList c v, targetTest productionList c target v o = true) ∧
      _root_.DLDS.Flow.Certificate.RootsClosed d c := by
  simp only [routeTests, List.forall_mem_append, List.forall_mem_cons,
    List.forall_mem_flatMap, List.forall_mem_map, List.mem_range, List.mem_filter, and_imp, _root_.DLDS.Flow.Positions.check,
    decide_eq_true_eq, rootDischargeAt_iff, _root_.DLDS.Flow.Certificate.Formed, _root_.DLDS.Flow.Certificate.RootsClosed]
  simp only [List.not_mem_nil, false_implies, forall_const, and_true]
  tauto

/-- Source and target maps exist exactly when the global checks and root checks pass and each listed row has the expected members. -/
theorem route_tests_iff (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) :
    (∃ source target, ∀ t ∈ routeTests d productionList c source target, t = true) ↔
      _root_.DLDS.Flow.Certificate.Formed d c ∧ _root_.DLDS.Flow.wellFormedB d = true ∧
      (∀ v ∈ d.NODES, ¬ ExtraProductionRoute productionList c v ∧ ¬ MissingProductionRoute productionList c v) ∧
      _root_.DLDS.Flow.Certificate.RootsClosed d c := by
  classical
  constructor
  · rintro ⟨s,t,pass⟩
    obtain ⟨exp,dom,src,dst,root⟩ := (route_tests_pass_iff ..).mp pass
    exact ⟨exp,dom,fun v hv => ⟨(no_extra_iff ..).mpr ⟨s,src v hv⟩,
      (no_missing_iff ..).mpr ⟨t,dst v hv⟩⟩,root⟩
  · rintro ⟨exp,dom,rows,root⟩
    have sourceAt (v : Vertex) (hv : v ∈ d.NODES) := (no_extra_iff ..).mp (rows v hv).1
    have targetAt (v : Vertex) (hv : v ∈ d.NODES) := (no_missing_iff ..).mp (rows v hv).2
    let s (v : Vertex) := if hv : v ∈ d.NODES then (sourceAt v hv).choose v else fun _ => ⟨0,0,0,0⟩
    let t (v : Vertex) := if hv : v ∈ d.NODES then (targetAt v hv).choose v else fun _ => 0
    refine ⟨s,t,(route_tests_pass_iff ..).mpr ⟨exp,dom,?_,?_,root⟩⟩
    · intro v hv a ha
      simpa only [sourceTest,s,dif_pos hv] using (sourceAt v hv).choose_spec a ha
    · intro v hv o ho
      simpa only [targetTest,t,dif_pos hv] using (targetAt v hv).choose_spec o ho

/-- A strong certificate admits both provenance maps because its stored and expected lists agree at every listed vertex. -/
theorem accepted_has_route_tests (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate)
    (h : _root_.DLDS.Flow.Certificate.Accepted (kernel productionList) d c) :
    ∃ source target, ∀ t ∈ routeTests d productionList c source target, t = true := by
  apply (route_tests_iff ..).mpr
  refine ⟨h.1,h.2.1.1.1,?_,h.2.2⟩
  intro v hv
  have eq := h.2.1.2 v hv
  constructor
  · rintro ⟨r,mem,absent⟩
    exact absent (eq ▸ mem)
  · rintro ⟨r,mem,absent⟩
    exact absent (eq.symm ▸ mem)

/-- If stored rows contain all productions from their own premises, they contain every finite-fuel evaluation on the domain. -/
theorem evaluate_subset_rows (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (rows : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (dom : _root_.DLDS.Flow.WellFormed d)
    (closed : ∀ v ∈ d.NODES, DLDS.Flow.ProductionRows.step productionList d rows v ⊆ rows v) :
    ∀ fuel v, v ∈ d.NODES → DLDS.Flow.ProductionRows.evaluate productionList d fuel v ⊆ rows v := by
  intro fuel
  induction fuel with
  | zero => intro v _; exact List.nil_subset _
  | succ fuel ih =>
    intro v hv
    apply List.Subset.trans _ (closed v hv)
    apply DLDS.Size.Witness.step_mono_predecessors
    intro u hu
    exact ih u (DLDS.Flow.predecessor_props d dom hu).1

/-- Table-relative validity is equivalent to the existence of a certificate and two provenance maps passing every route test. -/
theorem valid_iff_route_tests (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) :
    DLDS.Flow.ValidWith productionList d ↔ ∃ c source target, ∀ t ∈ routeTests d productionList c source target, t = true := by
  constructor
  · intro valid
    obtain ⟨c,h⟩ := (DLDS.Flow.main_with productionList d ⟨d,[]⟩).2.1.mp valid
    exact ⟨c,accepted_has_route_tests d productionList c h⟩
  · rintro ⟨c,pass⟩
    obtain ⟨exp,dom,rows,roots⟩ := (route_tests_iff ..).mp pass
    have supported (v : Vertex) (hv : v ∈ d.NODES) :
        _root_.DLDS.Flow.Certificate.row c v ⊆ DLDS.Flow.ProductionRows.step productionList d (_root_.DLDS.Flow.Certificate.row c) v := by
      intro r hr
      by_contra absent
      exact (rows v hv).1 ⟨r,hr,by simpa only [_root_.DLDS.Flow.Certificate.expectedRow,exp.1] using absent⟩
    have closed (v : Vertex) (hv : v ∈ d.NODES) :
        DLDS.Flow.ProductionRows.step productionList d (_root_.DLDS.Flow.Certificate.row c) v ⊆ _root_.DLDS.Flow.Certificate.row c v := by
      intro r hr
      by_contra absent
      exact (rows v hv).2 ⟨r,by simpa only [_root_.DLDS.Flow.Certificate.expectedRow,exp.1] using hr,absent⟩
    refine ⟨dom,DLDS.Flow.domain_levels d dom,(DLDS.Flow.Kernel.rootsB_iff ..).mpr ?_⟩
    intro v hv terminal
    obtain ⟨live,allClosed⟩ := roots v hv terminal
    obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ live
    have forward := DLDS.Size.Witness.local_subset_evaluate productionList d (_root_.DLDS.Flow.Certificate.row c) dom supported
      (stdFuel d) v hv (by have bound := countAbove_le d v; unfold stdFuel; omega)
    exact ⟨List.ne_nil_of_mem (forward hr),fun z hz =>
      allClosed z (evaluate_subset_rows productionList d (_root_.DLDS.Flow.Certificate.row c) dom closed _ v hv hz)⟩

/-- One false entry in the route-test list bounds the whole product by its length times the number of failing pairs. -/
theorem route_tests_density {X : Type*} [Fintype X] (C : X → Bool)
    (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate)
    (source : Vertex → Nat → Origin) (target : Vertex → Origin → Nat)
    (h : ∃ t ∈ routeTests d productionList c source target, t = false) :
    let tests := routeTests d productionList c source target
    Fintype.card (X × Fin tests.length) ≤ tests.length *
      Fintype.card {p : X × Fin tests.length // (C p.1 && tests.get p.2) = false} := by
  obtain ⟨_,mem,rfl⟩ := h
  obtain ⟨i,hi⟩ := List.get_of_mem mem
  exact BinarySelector.failed_selector_count C _ i hi

end DLDS.Search.RouteTests

