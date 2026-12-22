import DLDS.Search.SelectorAssembly
import DLDS.Search.SelectorPayload


namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared DLDS.Search.Circuit.Permitted
open DLDS.Search.SelectorRegister DLDS.Search.ReadingSelectors
open DLDS.Search.CombinedOracle (combinedProgram)
open DLDS.Flow.Circuit (indexedFailure)
open DLDS.Flow.Positions (positions)

/-- Read a cell header with zero padding beyond its two complete index fields. -/
def headerWire {w} (x : Fin (2+2*w) → Bool) (i : Nat) : Bool :=
  if hi : i < 2+2*w then x ⟨i,hi⟩ else false

/-- One local circuit transition on a header and its two materialized premise fields. -/
def cellTransition {F I : Nat} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (w : Nat)
    (x : Fin (2+2*w) → Bool) :=
  let (tag,i,j,_) := unpack w (headerWire x)
  productionBits (I := I) basis d productionList w tag i j

/-- A register tag outside the three productions cannot select a route. -/
theorem selected_absent (productionList d tag i j l r) (one : tag ≠ 1) (two : tag ≠ 2) (three : tag ≠ 3) :
    selectedRoute productionList d tag i j l r = none := by
  cases h : entryAt productionList d i with
  | none => simp [selectedRoute,h]
  | some z => rcases z with ⟨v,p⟩; cases p <;> simp [selectedRoute,h,productionTag,one,two,three]

/-- Local production selection commutes with assembly of an optional selector. -/
theorem selected_children (productionList d tag i j) (left right : Option Selector) :
    selectedRoute productionList d tag i j (left.bind (run productionList d)) (right.bind (run productionList d)) =
    (match tag with
      | 1 => some (Selector.hyp i j)
      | 2 => left.map (Selector.intro i j)
      | 3 => do return Selector.elim i j (← left) (← right)
      | _ => none).bind (run productionList d) := by
  split
  · exact selected_hyp .. 
  · exact selected_intro ..
  · exact selected_elim ..
  · exact selected_absent _ _ _ _ _ _ _ (by omega) (by omega) (by omega)

/-- Interpreting the assembled cells yields the exact run of the decoded selector at every offset. -/
theorem cellValues_represents {F I : Nat} (basis : Fin F → Formula) (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList)
    (h w off : Nat) (bits : DLDS.Search.Circuit.Bits) (capacity : ([]::graphWords d).length ≤ 2^I)
    (support : ∀ v p, (v,p) ∈ productionList → ∃ a, basis a = v.FORMULA) :
    RepresentsResult (I := I) (w := w) basis d productionList
      (cellValues w (cellTransition (I := I) basis d productionList w) bits h off)
      ((decodeRegister h w (dropBits off bits)).bind (run productionList d)) := by
  induction h generalizing off with
  | zero => exact zero_represents basis d productionList
  | succ h ih =>
    let x : Fin (2+2*w) → Bool := fun j => bits (off+j)
    let b := dropBits off bits
    let l := off+(2+2*w)
    let r := l+registerWidth h w
    have tag : field 2 0 (headerWire x) = field 2 0 b := by
      apply field_congr; intro i; simp [headerWire,x,b,dropBits,show (i:Nat) < 2+2*w by have := i.isLt; omega]
    have iEq : field w 0 (dropBits 2 (headerWire x)) = field w 0 (dropBits 2 b) := by
      apply field_congr; intro i; simp [headerWire,x,b,dropBits,show 2+(i:Nat) < 2+2*w by have := i.isLt; omega]
    have jEq : field w 0 (dropBits w (dropBits 2 (headerWire x))) = field w 0 (dropBits w (dropBits 2 b)) := by
      apply field_congr; intro i; simp [headerWire,x,b,dropBits,show 2+(w+(i:Nat)) < 2+2*w by have := i.isLt; omega]
    have lb : dropBits w (dropBits w (dropBits 2 b)) = dropBits l bits := by
      funext j; change bits (off+(2+(w+(w+j)))) = bits ((off+(2+2*w))+j); congr 1; omega
    have rb : dropBits (registerWidth h w) (dropBits l bits) = dropBits r bits := by
      funext j; change bits (l+(registerWidth h w+j)) = bits ((l+registerWidth h w)+j); congr 1; omega
    simp only [cellValues,cellTransition,decodeRegister,unpack]
    change RepresentsResult (I := I) (w := w) basis d productionList (productionBits basis d productionList w
       (field 2 0 (headerWire x)) _ _ _ _) _
    rw [tag,iEq,jEq]
    have result := productionBits_correct basis d productionList (field 2 0 b) (field w 0 (dropBits 2 b)) (field w 0 (dropBits w (dropBits 2 b))) (field_lt w 0 (dropBits 2 b))
      _ _ _ _ (ih l) (ih r) capacity support
    rw [selected_children] at result
    simpa only [b,lb,rb,l,r] using result


/-- Local instruction budget for a selector cell, including its share of the final output instruction. -/
def nodeCost (_productionList : _root_.DLDS.Flow.ProductionList) (F I w : Nat) := cellCost (2+2*w) (resultWidth F I w) + 1


/-- Registers which agree on their finite input interval have the same failure bit. -/
theorem marked_congr (productionList d h w) {a b : DLDS.Search.Circuit.Bits}
    (eq : ∀ i < registerWidth h w, a i = b i) : markedRegister productionList d h w a = markedRegister productionList d h w b := by
  simp only [markedRegister,decodeRegister_congr h w eq]


/-- The selector register starts immediately after the layout's original inputs. -/
def suffixWires (n k : Nat) : Fin k → Fin (n+k) := Fin.natAdd n


end DLDS.Search.ReadingOracle

