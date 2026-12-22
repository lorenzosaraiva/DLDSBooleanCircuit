import DLDS.Search.ReadingSlot
import DLDS.Search.ReadingLookup
import DLDS.Search.ReadingPrefixSlots
import DLDS.Search.FactoredRoutes

namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Permitted DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
open DLDS.ProofSearch.GridSearch (wordValue wordBits)
open DLDS.Search.SelectorRegister DLDS.Search.ReadingSelectors

private def fieldAt {n w} (x : Fin (2+2*w) → Expr n) (k start : Nat) (h : start+k ≤ 2+2*w) :=
  fun j : Fin k => x ⟨start+j,by have := j.isLt; omega⟩

def outputBit {n F I w} (d : Graph) (v : Vertex) (i : Nat) (b : Fin (1+(F+I)) → Expr n) :
    Fin (resultWidth F I w) → Expr n :=
  let closed := rootExpr (F := F) (I := I) [⟨.constant true,b⟩]
  Fin.cases ((Expr.constant (d.NODES.contains v && (Graph.neighborhood.outgoing v d).isEmpty)).conj closed.neg)
    (Fin.cases (.constant true) (Fin.addCases (fun j => .constant (wordBits w i j)) b))

private def successBits {F I w} (d : Graph) (v : Vertex) (i : Nat) (b : Fin (1+(F+I)) → Bool) :=
  let closed := (rootExpr (F := F) (I := I) [payloadSlot b]).value (fun _ => false)
  resultBits (d.NODES.contains v && (Graph.neighborhood.outgoing v d).isEmpty && !closed) true (wordBits w i) b

private theorem outputBit_value {n F I w} (d : Graph) (v : Vertex) (i : Nat) (b : Fin (1+(F+I)) → Expr n)
    (s : DLDS.Search.Circuit.Bits) (j : Fin (resultWidth F I w)) :
    (outputBit d v i b j).value s = successBits d v i (fun k => (b k).value s) j := by
  refine Fin.cases ?_ (fun z => Fin.cases ?_ (fun q => Fin.addCases (fun a => ?_) (fun a => ?_) q) z) j <;>
    simp only [outputBit,successBits,resultBits,Fin.cases_succ,Fin.cases_zero,Fin.addCases_left,Fin.addCases_right] <;>
    simp [rootExpr,payloadSlot,Expr.value,Expr.value_any,Expr.value_all,Expr.value_disj,Function.comp_def] <;> rfl

private def premiseData {n w Q} (x : Fin ((w+Q)+1+1) → Expr n) : Fin Q → Expr n :=
  fun k => x ((k.natAdd w).succ.succ)

private def childVertex {w Q} (productionList : _root_.DLDS.Flow.ProductionList) (x : Fin ((w+Q)+1+1) → Bool) : Option Vertex :=
  if x (0 : Fin ((w+Q)+1)).succ then
    productionList[wordValue (fun i : Fin w => x ((i.castAdd Q).succ.succ))]?.map Prod.fst else none

private theorem result_from_vertex {w Q} (productionList : _root_.DLDS.Flow.ProductionList) (x : Fin ((w+Q)+1+1) → Bool) :
    readResult (w := w) (Q := Q) productionList x = (childVertex (w := w) (Q := Q) productionList x).map
      (fun v => (v, fun k : Fin Q => x ((k.natAdd w).succ.succ))) := by
  simp only [readResult,childVertex]; split <;> simp [Option.map_map,Function.comp_def]

def withVertex {n w Q} (productionList : _root_.DLDS.Flow.ProductionList) (x : Fin ((w+Q)+1+1) → Expr n)
    (f : Option Vertex → Expr n) : Expr n :=
  let field := fun i : Fin w => x ((i.castAdd Q).succ.succ)
  let active := (x (0 : Fin ((w+Q)+1)).succ).conj (indexSelect productionList field (fun _ _ => .constant true))
  branch active (indexSelect productionList field (fun _ e => f (some e.1))) (f none)

private theorem withVertex_value {n w Q} (productionList : _root_.DLDS.Flow.ProductionList) (x : Fin ((w+Q)+1+1) → Expr n)
    (f : Option Vertex → Expr n) (s : DLDS.Search.Circuit.Bits) :
    (withVertex (w := w) (Q := Q) productionList x f).value s =
      (f (childVertex (w := w) (Q := Q) productionList (fun i => (x i).value s))).value s := by
  simp only [withVertex,branch_value,Expr.value,indexSelect_value,childVertex]
  cases hl : (x (0 : Fin ((w+Q)+1)).succ).value s <;>
    cases he : productionList[wordValue (fun i : Fin w => (x ((i.castAdd Q).succ.succ)).value s)]? <;>
    simp [hl,he,Option.any,Expr.value]

def attached {α} (v : Option Vertex) (x : α) := v.map (fun a => (a,x))

def entryOutput {n F I w} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production) (i : Nat)
    (j : Fin w → Expr n) (l r : Option Vertex) (a b : Fin (1+(F+I)) → Expr n) (out : Fin (resultWidth F I w)) :=
  let inputs := fun u => (premises p (attached l a) (attached r b) u).map fun x => (⟨.constant true,x⟩ : RouteSlot n _)
  indexSelect (ruleRouteSlots basis d inputs v p) j (fun _ x =>
    let y := prepareSlot basis d v p inputs x
    y.live.conj (outputBit d v i y.payload out))

theorem premises_short {α} (p : Production) (l r : Option (Vertex × α)) (u) :
    (premises p l r u).length ≤ 1 := by
  cases p <;> cases l <;> cases r <;> simp [premises,atPort] <;> split_ifs <;> simp

private theorem entryOutput_value {n F I w} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production) (i : Nat)
    (j : Fin w → Expr n) (l r : Option Vertex) (a b : Fin (1+(F+I)) → Expr n) (out : Fin (resultWidth F I w))
    (s : DLDS.Search.Circuit.Bits) :
    (entryOutput basis d v p i j l r a b out).value s =
    (selectedPayload basis d v p (attached l (fun k => (a k).value s)) (attached r (fun k => (b k).value s))
       (wordValue (fun k => (j k).value s))).any (fun t => successBits d v i t out) := by
  let input := fun u => (premises p (attached l a) (attached r b) u).map fun x => (⟨.constant true,x⟩ : RouteSlot n _)
  let frozen := fun u => (premises p (attached l (fun k => (a k).value s)) (attached r (fun k => (b k).value s)) u).map payloadSlot
  have relate u : List.Forall₂ (fun (x : RouteSlot n _) (y : RouteSlot 0 _) => x.value s = y.value (fun _ => false)) (input u) (frozen u) := by
    let ev := fun (x : Fin (1+(F+I)) → Expr n) k => (x k).value s
    have same (o : Option Vertex) (x : Fin (1+(F+I)) → Expr n) :
        attached o (ev x) = (attached o x).map (Prod.map id ev) := by cases o <;> rfl
    change List.Forall₂ _ _ ((premises p (attached l (ev a)) (attached r (ev b)) u).map payloadSlot)
    rw [same,same,premises_map,List.map_map]
    unfold input
    have all (xs : List (Fin (1+(F+I)) → Expr n)) :
        List.Forall₂ (fun (x : RouteSlot n _) (y : RouteSlot 0 _) => x.value s=y.value (fun _ => false))
        (xs.map fun x => ⟨.constant true,x⟩) (xs.map (payloadSlot ∘ ev)) := by
      induction xs with | nil => exact .nil | cons _ _ ih => exact .cons rfl ih
    exact all _
  have eq := slots_congr basis d v p input frozen s (fun _ => false) relate
  have short u : (input u).length ≤ 1 := by simpa [input] using premises_short p (attached l a) (attached r b) u
  let ix := wordValue (fun k => (j k).value s)
  have take := rule_live_index basis d v p input short s ix
  change (indexSelect (ruleRouteSlots basis d input v p) j (fun _ q => (prepareSlot basis d v p input q).live.conj (outputBit d v i (prepareSlot basis d v p input q).payload out))).value s =
    ((selected ((ruleRouteSlots basis d frozen v p).map (fun e => e.value (fun _ => false))))[ix]?).any (fun q => successBits d v i q out)
  rw [indexSelect_value,← eq,take,List.getElem?_map]
  change ((ruleRouteSlots basis d input v p)[ix]?).any _ = _
  cases hh : (ruleRouteSlots basis d input v p)[ix]? with
  | none => rfl
  | some x =>
    cases hv : x.live.value s <;> simp [Option.any,RouteSlot.value,Expr.value,outputBit_value,hv]

/-- A cell compares the header to stored table indices, reads each premise port, and selects a live rule slot. -/
def structuredCell {n F I} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (w : Nat)
    (x : Fin (2+2*w) → Expr n) (l r : Fin (resultWidth F I w) → Expr n) (out : Fin (resultWidth F I w)) : Expr n :=
  let tag := fieldAt x 2 0 (by omega)
  let i := fieldAt x w 2 (by omega)
  let j := fieldAt x w (2+w) (by omega)
  indexSelect productionList i fun index e =>
    if DLDS.Flow.ProductionRows.authorizedB d e.1 e.2 then
      (indexMatch tag (productionTag e.2)).conj
        (withVertex (w := w) (Q := 1+(F+I)) productionList l fun lv =>
          withVertex (w := w) (Q := 1+(F+I)) productionList r fun rv =>
            entryOutput basis d e.1 e.2 index j lv rv (premiseData l) (premiseData r) out)
    else .constant false

/-- The structured cell computes the original transition, including on arbitrary, ill-formed premise fields. -/
theorem structuredCell_value {n F I} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (w : Nat)
    (x : Fin (2+2*w) → Expr n) (l r : Fin (resultWidth F I w) → Expr n) (out : Fin (resultWidth F I w))
    (s : DLDS.Search.Circuit.Bits) :
    (structuredCell basis d productionList w x l r out).value s =
      cellTransition (I := I) basis d productionList w (fun k => (x k).value s) (fun k => (l k).value s) (fun k => (r k).value s) out := by
  let bits := fun k => (x k).value s
  have hd (k start) (hh : start+k ≤ 2+2*w) :
      wordValue (fun i => (fieldAt x k start hh i).value s) = field k 0 (dropBits start (headerWire bits)) := by
    unfold field; apply congrArg wordValue; funext i
    simp [fieldAt,dropBits,headerWire,bits,show start+(i:Nat)<2+2*w by have := i.isLt; omega]
  simp only [structuredCell,indexSelect_value,cellTransition,unpack,productionBits]
  let idx := field w 0 (dropBits 2 (headerWire bits))
  let tg := field 2 0 (headerWire bits)
  let pos := field w 0 (dropBits w (dropBits 2 (headerWire bits)))
  have ht : wordValue (fun i => (fieldAt x 2 0 (by omega) i).value s) = tg := hd 2 0 _
  have hi : wordValue (fun i => (fieldAt x w 2 (by omega) i).value s) = idx := hd w 2 _
  have hj : wordValue (fun i => (fieldAt x w (2+w) (by omega) i).value s) = pos := by
    rw [hd]; unfold pos field; apply congrArg wordValue; funext k
    simp [dropBits,Nat.add_assoc]
  change _ = productionBits (I := I) basis d productionList w tg idx pos (fun k => (l k).value s) (fun k => (r k).value s) out
  unfold productionBits
  rw [hi]
  cases he : productionList[idx]? with
  | none => simp [entryAt,he,Option.any,bind,Option.bind]
  | some e =>
    obtain ⟨v,p⟩ := e
    by_cases ha : authorizedB d v p = true <;> by_cases tag : tg = productionTag p
    all_goals simp only [entryAt,he,bind,Option.bind,ha,tag,if_true,if_false,Option.any_some,Expr.value,
      indexMatch_value,ht,decide_true,decide_false,Bool.false_and,Bool.true_and,withVertex_value,entryOutput_value,hj]
    all_goals first | rfl | skip
    rw [result_from_vertex,result_from_vertex]
    unfold attached premiseData
    split <;> simp_all [Option.any,successBits,Option.pure_def]

end DLDS.Search.ReadingOracle
