import DLDS.Search.BinarySelector
import DLDS.Search.Circuit.CombinedPrograms.Oracle


namespace DLDS.Search.SelectorOracle

open DLDS.Flow (Certificate)
open DLDS.Flow.Certificate (Accepted)
open DLDS.Flow.Positions
open DLDS.Flow.ProductionRows (kernel)
open DLDS.Flow.Circuit (indexedFailure program)
open DLDS.Search.BinarySelector
open DLDS.Search.Circuit DLDS.Search.Circuit.Permitted

/-- A natural index is marked exactly when its position exists and the selected local check fails. -/
theorem indexedFailure_iff (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : Certificate) (i : Nat) :
    indexedFailure productionList d c i = true ↔
      ∃ p, (positions d)[i]? = some p ∧ check (kernel productionList) d c p = false := by
  simp only [indexedFailure, List.getD_eq_getElem?_getD, List.getElem?_map]
  cases h : (positions d)[i]? with
  | none => simp
  | some p => simp

/-- At every selector, including padding, the circuit failure bit is the negation of the binary test. -/
theorem indexedFailure_eq_not_binaryTest (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : Certificate)
    (i : Fin (2 ^ selectorWidth d)) :
    indexedFailure productionList d c i.val = !binaryTest (kernel productionList) d c i := by
  simp only [indexedFailure, binaryTest, List.getD_eq_getElem?_getD, List.getElem?_map]
  cases (positions d)[i.val]? <;> rfl

/-- An accepted certificate has no marked natural index. -/
theorem accepted_no_marked {productionList : _root_.DLDS.Flow.ProductionList} {d : Graph} {c : Certificate}
    (h : Accepted (kernel productionList) d c) : ∀ i, indexedFailure productionList d c i = false := by
  intro i
  apply Bool.eq_false_iff.mpr
  intro marked
  obtain ⟨p, hp, fails⟩ := (indexedFailure_iff ..).mp marked
  have passes := (positions_pass_iff ..).mpr h p (List.mem_iff_getElem?.mpr ⟨i, hp⟩)
  simp [passes] at fails


/-- For a rejected certificate, twice the position count times the marked-index count bounds the selector space. -/
theorem rejected_marked_density {productionList : _root_.DLDS.Flow.ProductionList} {d : Graph} {c : Certificate}
    (h : ¬ Accepted (kernel productionList) d c) :
    2 ^ selectorWidth d ≤ 2 * (positions d).length *
      Fintype.card {i : Fin (2 ^ selectorWidth d) // indexedFailure productionList d c i.val = true} := by
  let e : {p : Unit × Fin (2 ^ selectorWidth d) // (true && binaryTest (kernel productionList) d c p.2) = false} ≃
      {i : Fin (2 ^ selectorWidth d) // indexedFailure productionList d c i.val = true} := {
    toFun := fun p => ⟨p.val.2, by simpa [indexedFailure_eq_not_binaryTest] using p.property⟩
    invFun := fun i => ⟨((), i.val), by simpa [indexedFailure_eq_not_binaryTest] using i.property⟩
    left_inv := fun _ => rfl
    right_inv := fun _ => rfl }
  have bound := rejected_binary_density (fun _ : Unit => true) _ _ _ h
  rw [Fintype.card_congr e] at bound
  simpa using bound

/-- On a fitting encoding of an accepted certificate, the verification oracle fixes the complete input state. -/
theorem oracle_identity_of_accepted {F} (l : Layout F) (graph : Graph) (productionList : _root_.DLDS.Flow.ProductionList)
    (shape profiles fits index) (target : Bool)
    (sc : l.shapes.length ≤ 2^l.shapeBits)
    (ic : (positions graph).length ≤ 2^l.indexBits)
    (wc : ([] :: graphWords l.shapes[shape].graph).length ≤ 2^l.wordBits)
    (support : ∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA)
    (accepted : Accepted (kernel productionList) graph (certificate l.shapes[shape].graph l.shapes[shape].keys profiles)) :
    eval (program l graph productionList).oracle (inputTarget (program l graph productionList) (l.encode shape profiles fits index) target) =
      inputTarget (program l graph productionList) (l.encode shape profiles fits index) target := by
  rw [DLDS.Flow.Circuit.oracle_xor l graph productionList shape profiles fits index target sc ic wc support,
    accepted_no_marked accepted]
  simp

/-- With the minimal selector width, the oracle XORs the target with the negated binary test and restores the other wires. -/
theorem oracle_xor_selector {F} (l : Layout F) (graph : Graph) (productionList : _root_.DLDS.Flow.ProductionList)
    (shape profiles fits index) (target : Bool)
    (sc : l.shapes.length ≤ 2^l.shapeBits)
    (ic : (positions graph).length ≤ 2^l.indexBits)
    (wc : ([] :: graphWords l.shapes[shape].graph).length ≤ 2^l.wordBits)
    (support : ∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA)
    (width : l.indexBits = selectorWidth graph) :
    eval (program l graph productionList).oracle (inputTarget (program l graph productionList) (l.encode shape profiles fits index) target) =
      inputTarget (program l graph productionList) (l.encode shape profiles fits index)
        (target ^^ !binaryTest (kernel productionList) graph
          (certificate l.shapes[shape].graph l.shapes[shape].keys profiles)
          (Fin.cast (congrArg (fun w => 2 ^ w) width) index)) := by
  rw [DLDS.Flow.Circuit.oracle_xor l graph productionList shape profiles fits index target sc ic wc support]
  exact congrArg (fun bit => inputTarget (program l graph productionList) (l.encode shape profiles fits index)
    (target ^^ bit)) (indexedFailure_eq_not_binaryTest productionList graph _
      (Fin.cast (congrArg (fun w => 2 ^ w) width) index))

end DLDS.Search.SelectorOracle
