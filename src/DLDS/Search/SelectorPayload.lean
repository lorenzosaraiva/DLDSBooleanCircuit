import DLDS.Search.SelectorProduction


namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Permitted DLDS.Search.ReadingSelectors
open DLDS.Flow.Routes (Route)
open DLDS.Search.SelectorRegister
open DLDS.ProofSearch.GridSearch (wordValue wordBits)

/-- The cell stores the mark, the live flag, the selected entry and one route payload. -/
abbrev resultWidth (F I w : Nat) := (w+(1+(F+I)))+1+1

/-- Assemble the output field vector without changing any bit of the route encoding. -/
def resultBits {w Q : Nat} (mark live : Bool) (entry : Fin w → Bool) (route : Fin Q → Bool) :
    Fin ((w+Q)+1+1) → Bool := Fin.cases mark (Fin.cases live (Fin.addCases entry route))

/-- Recover the vertex of a live premise from its selected table entry, retaining its payload. -/
def readResult {w Q : Nat} (productionList : _root_.DLDS.Flow.ProductionList) (x : Fin ((w+Q)+1+1) → Bool) :
    Option (Vertex × (Fin Q → Bool)) :=
  if x (0 : Fin ((w+Q)+1)).succ then
    productionList[wordValue (fun i : Fin w => x ((i.castAdd Q).succ.succ))]?.map
      (fun e => (e.1,fun i : Fin Q => x ((i.natAdd w).succ.succ)))
  else none


/-- A live payload with a known table entry returns its vertex and all original route bits. -/
theorem readResult_live {w Q} (productionList : _root_.DLDS.Flow.ProductionList) (i v p) (r : Fin Q → Bool) (mark)
    (fits : i < 2^w) (entry : productionList[i]? = some (v,p)) :
    readResult productionList (resultBits mark true (wordBits w i) r) = some (v,r) := by
  simp only [readResult,resultBits,Fin.cases_succ,Fin.cases_zero,Fin.addCases_left,Fin.addCases_right,if_true,DLDS.ProofSearch.GridSearch.wordValue_wordBits w i fits,entry,Option.map_some]

/-- Mark a semantic result exactly at a listed terminal with an open dependency or word. -/
def rootFailure (d : Graph) : Option (Vertex × Route) → Bool
  | none => false
  | some (v,r) => d.NODES.contains v && (Graph.neighborhood.outgoing v d).isEmpty && !(r.1.isEmpty && r.2.isEmpty)

theorem rootFailure_test (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (s : Option Selector) :
    rootFailure d (s.bind (run productionList d)) =
    (match s with | some t => !selectorTest productionList d t | none => false) := by
  cases s with
  | none => rfl
  | some s => cases he : run productionList d s with
    | none => simp [rootFailure,selectorTest,he]
    | some z => rcases z with ⟨v,r⟩; simp [rootFailure,selectorTest,he]

/-- An output is correctly represented when its vertex, live payload, fit and root mark agree. -/
def RepresentsResult {F I w : Nat} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList)
    (x : Fin (resultWidth F I w) → Bool) (res : Option (Vertex × Route)) : Prop :=
  readResult (w := w) (Q := 1+(F+I)) productionList x = res.map (Prod.map id (routeBits (I := I) basis (graphWords d))) ∧
  (∀ v r, res = some (v,r) → RouteFits basis (graphWords d) r) ∧ x 0 = rootFailure d res

/-- The padding for a missing child represents absence. -/
theorem zero_represents {F I w} (basis : Fin F → Formula) (d productionList) :
    RepresentsResult (I := I) (w := w) basis d productionList (fun _ => false) none := by
  simp [RepresentsResult,readResult,rootFailure]

def productionBits {F I : Nat} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (w tag i j : Nat)
    (l r : Fin (resultWidth F I w) → Bool) : Fin (resultWidth F I w) → Bool :=
  let result := do
    let (v,p) ← entryAt productionList d i
    if tag = productionTag p then
      let payload ← selectedPayload (I := I) basis d v p (readResult (w := w) productionList l) (readResult (w := w) productionList r) j
      return (v,payload)
    else none
  match result with
  | none => fun _ => false
  | some (v,b) =>
    let closed := (rootExpr (F := F) (I := I) [payloadSlot b]).value (fun _ => false)
    resultBits (d.NODES.contains v && (Graph.neighborhood.outgoing v d).isEmpty && !closed) true (wordBits w i) b

theorem payload_closed {F I} (basis : Fin F → Formula) (d : Graph) (r : Route)
    (fit : RouteFits basis (graphWords d) r) (capacity : ([]::graphWords d).length ≤ 2^I) :
    (rootExpr (F := F) (I := I) [payloadSlot (routeBits basis (graphWords d) r)]).value (fun _ => false) =
      (r.1.isEmpty && r.2.isEmpty) := by
  simpa [profileCheck] using rootExpr_correct (I := I) basis (graphWords d)
    [payloadSlot (routeBits basis (graphWords d) r)] [r] (fun _ => false)
    (.active rfl fit rfl .nil) capacity

/-- The local writer represents the selected production for arbitrary well-represented premises. -/
theorem productionBits_correct {F I w} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList)
    (tag i j) (bound : i < 2^w) (l r) (left right)
    (hl : RepresentsResult (I := I) (w := w) basis d productionList l left)
    (hr : RepresentsResult (I := I) (w := w) basis d productionList r right)
    (capacity : ([]::graphWords d).length ≤ 2^I)
    (support : ∀ v p, (v,p) ∈ productionList → ∃ a, basis a = v.FORMULA) :
    RepresentsResult (I := I) (w := w) basis d productionList (productionBits (I := I) basis d productionList w tag i j l r)
      (selectedRoute productionList d tag i j left right) := by
  cases e : entryAt productionList d i with
  | none => simpa [productionBits,selectedRoute,e] using zero_represents (I := I) (w := w) basis d productionList
  | some z =>
    obtain ⟨v,p⟩ := z
    by_cases same : tag = productionTag p
    · have fits := selectedPayload_correct (I := I) basis d v p left right j capacity
          (support v p (selected_of_entry e).1) (entryAt_eq.mp e).2 (fun x t h => h.elim (hl.2.1 x t) (hr.2.1 x t))
      have eq := fits.1
      rw [← hl.1,← hr.1] at eq
      cases hj : (DLDS.Flow.ProductionFlow.step (DLDS.Flow.ProductionRows.spec p) (premises p left right) v)[j]? with
      | none =>
        simpa [productionBits,selectedRoute,e,same,eq,hj] using zero_represents (I := I) (w := w) basis d productionList
      | some t =>
        have ft := fits.2 t (List.mem_of_getElem? hj)
        simp only [productionBits,selectedRoute,e,same,ite_true,bind,Option.bind_some,eq,hj,Option.map_some,pure,Option.pure_def]
        refine ⟨?_,?_,?_⟩
        · simpa [readResult_live productionList i v p _ _ bound (entryAt_eq.mp e).1]
        · rintro _ _ he
          cases he
          exact ft
        · simp [resultBits,rootFailure,payload_closed basis d t ft capacity]
    · simpa [productionBits,selectedRoute,e,same] using zero_represents (I := I) (w := w) basis d productionList

end DLDS.Search.ReadingOracle

