import DLDS.Flow.FactoredCertificate.Presentation
import DLDS.Size.Cost.CombinedRoutesComplete

namespace DLDS.Flow.FactoredCertificate
open Routes ProductionFlow DLDS.Size.CheckerCost DLDS.Size.VerifyCost
open DLDS.Search.AuthorizedPositions (Position)

/-- Costed lookup retains the first occurrence of a vertex key. -/
def rowLookupRun (v : Vertex) : List (Vertex × Row) → Row × Nat
  | [] => ([],8)
  | (key,row)::rest =>
    let cmp := vertexRun key v
    if cmp.1 then (row,8+cmp.2)
    else let tail := rowLookupRun v rest; (tail.1,8+cmp.2+tail.2)

def crossBlockRun (u : Use Vertex) (b : Block) : Block × Nat :=
  let ds := filterRun (fun d => if u.label.isEmpty then (true,8) else setGuardRun d u.label) b.dependencies
  let ps := flatMapRun (fun p => let w := consumeRun u.colour p; (w.1.toList,8+w.2)) b.paths
  (⟨ds.1,ps.1⟩,8+ds.2+ps.2)

def introduceBlockRun (a : Formula) (u : Use Vertex) (ss : List (Seed Vertex)) (b : Block) : Block × Nat :=
  let c := crossBlockRun u b
  let ds := mapRun (fun d => removeRun d a) c.1.dependencies
  let z := natRun u.colour 0
  let ps := flatMapRun (fun p => Costed.wordsRun false false z.1 p ss) c.1.paths
  (⟨ds.1,ps.1⟩,8+c.2+ds.2+z.2+ps.2)

def eliminateBlocksRun (u v : Use Vertex) (ss : List (Seed Vertex)) (left right : Block) : Block × Nat :=
  let a := crossBlockRun u left
  let b := crossBlockRun v right
  let ds := flatMapRun (fun x => mapRun (combinedRoutesRun x) a.1.dependencies) b.1.dependencies
  let common := filterRun (fun p => anyRun (naturalsRun p) b.1.paths) a.1.paths
  let z := natRun u.colour 0
  let w := natRun v.colour 0
  let ps := flatMapRun (fun p => Costed.wordsRun false false (z.1 && w.1) p ss) common.1
  (⟨ds.1,ps.1⟩,16+a.2+b.2+ds.2+common.2+z.2+w.2+ps.2)

def produceRun (f : Stored) (v : Vertex) : ProductionRows.Production → Row × Nat
  | .hyp ss =>
    let d := normalizeRun [v.FORMULA]
    let p := mapRun (fun s => (Seed.word s,8)) ss
    ([⟨[d.1],p.1⟩],16+d.2+p.2)
  | .intro a u ss =>
    let r := rowLookupRun u.port f.rows
    let x := mapRun (introduceBlockRun a u ss) r.1
    (x.1,8+r.2+x.2)
  | .elim u v ss =>
    let l := rowLookupRun u.port f.rows
    let r := rowLookupRun v.port f.rows
    let x := flatMapRun (fun b => mapRun (eliminateBlocksRun u v ss b) r.1) l.1
    (x.1,16+l.2+r.2+x.2)

def producedRowRun (xs : ProductionRows.ProductionEntries) (f : Stored) (v : Vertex) :=
  flatMapRun (fun (x,r) =>
    let eq := vertexRun x v
    if eq.1 then
      let ok := authorizationRun f.graph v r
      if ok.1 then let z := produceRun f v r; (z.1,16+eq.2+ok.2+z.2)
      else ([],16+eq.2+ok.2)
    else ([],8+eq.2)) xs

def inclusionRun (left right : Row) :=
  allRun (fun b => allRun (fun d =>
    let words := flatMapRun (fun q =>
      let member := anyRun (formulasRun d) q.dependencies
      (if member.1 then q.paths else [],8+member.2)) right
    let ok := allRun (fun p => anyRun (naturalsRun p) words.1) b.paths
    (ok.1,8+words.2+ok.2)) b.dependencies) left

def rootClosedRun (r : Row) :=
  let live := rootLiveRun r
  if live.1 then
    let ok := allRun (fun b =>
      if b.dependencies.isEmpty || b.paths.isEmpty then (true,8)
      else
        let ds := allRun (fun d => (d.isEmpty,8)) b.dependencies
        if ds.1 then let ps := allRun (fun p => (p.isEmpty,8)) b.paths; (ps.1,16+ds.2+ps.2)
        else (false,16+ds.2)) r
    (ok.1,8+live.2+ok.2)
  else (false,8+live.2)

def checkRun (xs : ProductionRows.ProductionEntries) (g : Graph) (f : Stored) : Position → Bool × Nat
  | .graphIdentity => graphRun f.graph g
  | .rowKeyOrder =>
    let keys := mapRun (fun e => (e.1,8)) f.rows
    let cmp := listEqRun vertexRun keys.1 g.NODES
    (cmp.1,8+keys.2+cmp.2)
  | .structuralDomain => domainRun g
  | .productionRow _ v =>
    let r := rowLookupRun v f.rows
    let s := producedRowRun xs f v
    let l := inclusionRun r.1 s.1
    if l.1 then let h := inclusionRun s.1 r.1; (h.1,16+r.2+s.2+l.2+h.2)
    else (false,16+r.2+s.2+l.2)
  | .rootDischarge _ v =>
    let r := rowLookupRun v f.rows
    let c := rootClosedRun r.1
    (c.1,8+r.2+c.2)


/-- On a fixed graph the costed position check itself exceeds any function of entries. -/
theorem check_work_unbounded (g : Graph) (v : Vertex) (slot : Nat)
    (xs : ProductionRows.ProductionEntries) (budget : Nat → Nat) :
    ∃ f : Stored, f.graph = g ∧ entries f = 2 ∧
      budget (entries f) < (checkRun xs g f (.rootDischarge slot v)).2 := by
  let n := budget 2
  let f : Stored := ⟨g,[(v,paddedClosedRow n)]⟩
  obtain ⟨sz,_,live⟩ := padded_root_cost n
  have count : entries f = 2 := by simp [f,entries,sz]
  refine ⟨f,rfl,count,?_⟩
  rw [count]
  simp only [f,checkRun,rowLookupRun,vertex_result,decide_true,if_true,
    rootClosedRun,live]
  change n < _
  omega

private theorem lookup_value (v : Vertex) (rs : List (Vertex × Row)) :
    (rowLookupRun v rs).1 = ((rs.find? fun e => e.1 == v).map Prod.snd).getD [] := by
  induction rs with
  | nil => rfl
  | cons e es ih =>
    rcases e with ⟨x,r⟩
    by_cases h : x = v <;> simp [rowLookupRun,vertex_result,h,ih]

private theorem cross_value (u : Use Vertex) (b : Block) :
    (crossBlockRun u b).1 = crossed u b := by
  change (crossBlockRun u b).1 = Block.mk (b.dependencies.filter (fun d => u.label.isEmpty || depSetEq d u.label))
    (b.paths.filterMap (fun p => consume (edge (node 0 0 (#"") false false []) (node 0 0 (#"") false false []) u.colour u.label) p))
  simp only [crossBlockRun,filter_result,flatMap_result]
  congr 1
  · cases h : u.label.isEmpty <;> simp [h,setGuard_result]
  · induction b.paths with
    | nil => rfl
    | cons p ps ih =>
      have h : (consumeRun u.colour p).1 =
          consume (edge (node 0 0 (#"") false false []) (node 0 0 (#"") false false []) u.colour u.label) p := by
          cases p <;> simp [consumeRun,consume,natRun]
      simp only [List.flatMap_cons,List.filterMap_cons,ih,h]
      cases consume (edge (node 0 0 (#"") false false []) (node 0 0 (#"") false false []) u.colour u.label) p <;> rfl

private theorem resume_value (z : Bool) (p : ColourPath) (ss : List (Seed Vertex)) :
    (Costed.wordsRun false false z p ss).1 = continuations z p ss := by
  rw [Costed.words_result]
  rfl

private theorem intro_value (a : Formula) (u : Use Vertex) (ss : List (Seed Vertex)) (b : Block) :
    [(introduceBlockRun a u ss b).1] = introduction a u ss [b] := by
  simp [introduceBlockRun,introduction,map_result,flatMap_result,cross_value,remove_result,
    resume_value,natRun]

private theorem word_contains (p : ColourPath) (ps : List ColourPath) :
    (anyRun (naturalsRun p) ps).1 = ps.contains p := by
  apply Bool.eq_iff_iff.mpr
  simp only [any_result,naturals_result,List.any_eq_true,decide_eq_true_eq,List.contains_iff_mem]
  constructor
  · rintro ⟨x,hx,rfl⟩; exact hx
  · intro h; exact ⟨p,h,rfl⟩

private theorem elim_value (u v : Use Vertex) (ss : List (Seed Vertex)) (l r : Block) :
    [(eliminateBlocksRun u v ss l r).1] = elimination u v ss [l] [r] := by
  simp [eliminateBlocksRun,elimination,map_result,flatMap_result,cross_value,filter_result,
    word_contains,resume_value,natRun,combinedRoutes_result,List.product,List.map_flatMap,List.map_map,Function.comp_def]

private theorem produce_value (f : Stored) (v : Vertex) (prod : ProductionRows.Production) :
    (produceRun f v prod).1 = produce f.row v prod := by
  cases prod with
  | hyp ss => simp [produceRun,produce,hypotheses,normalize_result,map_result]
  | intro a u ss =>
    simp only [produceRun,map_result,lookup_value,produce,introduction,Stored.row]
    apply List.map_congr_left
    intro b _
    simpa [introduction] using intro_value a u ss b
  | elim u v ss =>
    simp only [produceRun,flatMap_result,map_result,lookup_value,produce,elimination,Stored.row]
    congr 1
    funext l
    apply List.map_congr_left
    intro r _
    simpa [elimination] using elim_value u v ss l r

private theorem produced_value (xs : ProductionRows.ProductionEntries) (f : Stored) (v : Vertex) :
    (producedRowRun xs f v).1 = producedRow xs f.graph f.row v := by
  simp only [producedRowRun,producedRow,flatMap_result]
  congr 1
  funext e
  obtain ⟨x,r⟩ := e
  by_cases h : x=v <;> cases z : ProductionRows.authorizedB f.graph v r <;>
    simp [h,z,vertex_result,authorization_result,produce_value]

private theorem dep_contains (d : Dep) (ds : List Dep) :
    (anyRun (formulasRun d) ds).1 = ds.contains d := by
  apply Bool.eq_iff_iff.mpr
  simp only [any_result,formulas_result,List.any_eq_true,decide_eq_true_eq,List.contains_iff_mem]
  constructor
  · rintro ⟨x,hx,rfl⟩; exact hx
  · intro h; exact ⟨d,h,rfl⟩

private theorem covering_words (r : Row) (d : Dep) :
    (flatMapRun (fun q : Block =>
      let member := anyRun (formulasRun d) q.dependencies
      (if member.1 then q.paths else [],8+member.2)) r).1 = wordsFor r d := by
  simp only [flatMap_result,dep_contains,wordsFor]
  induction r with
  | nil => rfl
  | cons q qs ih =>
    cases member : q.dependencies.contains d <;>
      simp only [List.flatMap_cons,List.filter_cons,member,if_false,if_true,Bool.false_eq_true,List.nil_append,ih]

private theorem inclusion_value (l r : Row) : (inclusionRun l r).1 = included l r := by
  simp only [inclusionRun,included,all_result,covering_words,word_contains]

private theorem root_value (r : Row) : (rootClosedRun r).1 = rootClosed r := by
  have block (b : Block) : ((if b.dependencies.isEmpty || b.paths.isEmpty then (true,8) else
        let ds := allRun (fun d => (d.isEmpty,8)) b.dependencies
        if ds.1 then let ps := allRun (fun p => (p.isEmpty,8)) b.paths; (ps.1,16+ds.2+ps.2)
        else (false,16+ds.2)) : Bool × Nat).1 =
      (b.dependencies.isEmpty || b.paths.isEmpty || (b.dependencies.all List.isEmpty && b.paths.all List.isEmpty)) := by
    cases b.dependencies.isEmpty <;> cases b.paths.isEmpty <;> cases h : b.dependencies.all List.isEmpty <;>
      simp [all_result, *]
  cases h : (r.any fun b => !b.dependencies.isEmpty && !b.paths.isEmpty) <;>
    simp only [rootClosedRun,rootClosed,rootLiveRun_result,h,reduceCtorEq,if_false,if_true,
      Bool.false_and,Bool.true_and,all_result] <;> try rfl
  congr 1
  funext b
  simpa only [all_result] using block b

/-- Erasing step counts recovers the factored verdict at every position. -/
theorem checkRun_result (xs : ProductionRows.ProductionEntries) (g : Graph) (f : Stored) (p : Position) :
    (checkRun xs g f p).1 = check xs g f p := by
  cases p with
  | graphIdentity => exact graph_result ..
  | rowKeyOrder => simp [checkRun,check,map_result,listEq_result vertexRun vertex_result]
  | structuralDomain => exact domain_result ..
  | rootDischarge i v => simp [checkRun,check,root_value,Stored.row,lookup_value]
  | productionRow i v =>
    cases h : included (f.row v) (producedRow xs f.graph f.row v) <;>
      simp [checkRun,check,equalRoutes,inclusion_value,produced_value,lookup_value,Stored.row] at h ⊢ <;> simp [h]

end DLDS.Flow.FactoredCertificate
