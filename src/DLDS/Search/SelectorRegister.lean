import DLDS.Search.ReadingSelectors
import DLDS.ProofSearch.GridSearch.BinaryWords


namespace DLDS.Search.SelectorRegister

open DLDS.Search.ReadingSelectors DLDS.Search.Circuit DLDS.Flow.Routes DLDS.Flow.Semantic
open DLDS.ProofSearch.GridSearch (wordValue)

/-- Total number of wires for the complete tree of cells, including the two tag bits in each cell. -/
def registerWidth (h w : Nat) : Nat := (2^h - 1) * (2 + 2*w)

/-- A nonempty register consists of its header and two equally large subregisters. -/
theorem width_succ (h w : Nat) :
    registerWidth (h+1) w = (2+2*w) + registerWidth h w + registerWidth h w := by
  have pos := Nat.two_pow_pos h
  have count : 2^(h+1)-1 = 1+(2^h-1)+(2^h-1) := by rw [pow_succ]; omega
  simp [registerWidth,count,Nat.add_mul]

/-- Read a little-endian field at a given wire offset. -/
def field (w off : Nat) (bits : DLDS.Search.Circuit.Bits) : Nat := wordValue fun i : Fin w => bits (off+i)

/-- The value of a field fits in its specified bit width, including zero-bit fields. -/
theorem field_lt (w off : Nat) (bits : DLDS.Search.Circuit.Bits) : field w off bits < 2^w := by
  simpa [field,wordValue] using
    (BitVec.ofBoolListLE (List.ofFn fun i : Fin w => bits (off+i))).isLt

/-- Join wire streams at a known boundary. -/
def joinBits (width : Nat) (head tail : DLDS.Search.Circuit.Bits) : DLDS.Search.Circuit.Bits :=
  fun i => if i < width then head i else tail (i-width)

/-- The wire stream obtained by skipping the specified number of wires. -/
def dropBits (width : Nat) (bits : DLDS.Search.Circuit.Bits) : DLDS.Search.Circuit.Bits := fun i => bits (width+i)

/-- Skipping a complete first field exposes exactly the second stream. -/
theorem drop_join (n : Nat) (a b : DLDS.Search.Circuit.Bits) : dropBits n (joinBits n a b) = b := by
  funext i
  simp [dropBits,joinBits]

/-- Construct a cell header and append the supplied subtree data. -/
def header (w tag i j : Nat) (tail : DLDS.Search.Circuit.Bits) : DLDS.Search.Circuit.Bits :=
  joinBits 2 (Nat.testBit tag) (joinBits w (Nat.testBit i) (joinBits w (Nat.testBit j) tail))

/-- Read a natural encoded by its low bits from the head of a stream. -/
theorem field_join {w x : Nat} (hx : x < 2^w) (tail : DLDS.Search.Circuit.Bits) :
    field w 0 (joinBits w (Nat.testBit x) tail) = x := by
  trans wordValue (DLDS.ProofSearch.GridSearch.wordBits w x)
  · apply congrArg wordValue
    funext i
    simp only [Nat.zero_add,joinBits,if_pos i.isLt]
    simp [DLDS.ProofSearch.GridSearch.wordBits,BitVec.getElem_eq_testBit_toNat,Nat.mod_eq_of_lt hx]
  · exact DLDS.ProofSearch.GridSearch.wordValue_wordBits w x hx

/-- Peel one header, retaining the natural tags and indices and the remaining stream. -/
def unpack (w : Nat) (bits : DLDS.Search.Circuit.Bits) : Nat × Nat × Nat × DLDS.Search.Circuit.Bits :=
  let a := dropBits 2 bits
  let b := dropBits w a
  (field 2 0 bits,field w 0 a,field w 0 b,dropBits w b)

/-- A header with in-range fields unpacks to its three values and its tail. -/
theorem unpack_header {w tag i j} (ht : tag < 4) (hi : i < 2^w) (hj : j < 2^w) (tail : DLDS.Search.Circuit.Bits) :
    unpack w (header w tag i j tail) = (tag,i,j,tail) := by
  simp [unpack,header,field_join (w := 2) ht,field_join hi,field_join hj,drop_join]

/-- Place the selector into a complete register. Unused subtrees are filled with zeroes. -/
def encodeRegister : (h w : Nat) → Selector → DLDS.Search.Circuit.Bits
  | 0,_,_ => fun _ => false
  | _+1,w,.hyp i j => header w 1 i j (fun _ => false)
  | h+1,w,.intro i j p => header w 2 i j (encodeRegister h w p)
  | h+1,w,.elim i j p q => header w 3 i j
      (joinBits (registerWidth h w) (encodeRegister h w p) (encodeRegister h w q))

def decodeRegister : (h w : Nat) → DLDS.Search.Circuit.Bits → Option Selector
  | 0,_,_ => none
  | h+1,w,bits =>
    let (tag,i,j,tail) := unpack w bits
    match tag with
    | 1 => some (.hyp i j)
    | 2 => (decodeRegister h w tail).map (.intro i j)
    | 3 => do
      let p ← decodeRegister h w tail
      let q ← decodeRegister h w (dropBits (registerWidth h w) tail)
      return .elim i j p q
    | _ => none

/-- Reading a field depends only on wires in its half-open interval. -/
theorem field_congr {w off} {a b : DLDS.Search.Circuit.Bits} (same : ∀ i : Fin w, a (off+i) = b (off+i)) :
    field w off a = field w off b := congrArg wordValue (funext same)

/-- Decoding reads only wires strictly below the register width. -/
theorem decodeRegister_congr (h w : Nat) {left right : DLDS.Search.Circuit.Bits}
    (same : ∀ i < registerWidth h w, left i = right i) :
    decodeRegister h w left = decodeRegister h w right := by
  induction h generalizing left right with
  | zero => rfl
  | succ h ih =>
    rw [width_succ] at same
    have t := field_congr (w := 2) (off := 0) (fun i => same _ (by have := i.isLt; omega))
    have a : field w 0 (dropBits 2 left) = field w 0 (dropBits 2 right) :=
      field_congr (fun i => same _ (by have := i.isLt; omega))
    have b : field w 0 (dropBits w (dropBits 2 left)) = field w 0 (dropBits w (dropBits 2 right)) :=
      field_congr (fun i => same _ (by have := i.isLt; omega))
    let tail := fun bits => dropBits w (dropBits w (dropBits 2 bits))
    have l : decodeRegister h w (tail left) = decodeRegister h w (tail right) :=
      ih (fun i hi => same _ (by omega))
    have r : decodeRegister h w (dropBits (registerWidth h w) (tail left)) =
        decodeRegister h w (dropBits (registerWidth h w) (tail right)) :=
      ih (fun i hi => same _ (by omega))
    simp only [decodeRegister,unpack,t,a,b,tail] at *
    rw [l,r]

/-- Decoding a selector in the declared height and index ranges returns that selector. -/
theorem decode_encode_register {s : Selector} {h w} (depth : s.height ≤ h) (indices : s.IndicesBelow (2^w)) :
    decodeRegister h w (encodeRegister h w s) = some s := by
  induction s generalizing h with
  | hyp i j =>
    cases h <;> simp [Selector.height] at depth
    exact (by simp [decodeRegister,encodeRegister,unpack_header (by decide : 1 < 4) indices.1 indices.2])
  | intro i j p ih =>
    cases h <;> simp [Selector.height] at depth
    simp [decodeRegister,encodeRegister,unpack_header (by decide : 2 < 4) indices.1 indices.2.1,ih depth indices.2.2]
  | elim i j p q ihm ihn =>
    cases h with
    | zero => simp [Selector.height] at depth
    | succ h =>
      simp [Selector.height] at depth
      have l := decodeRegister_congr h w (left := joinBits (registerWidth h w)
        (encodeRegister h w p) (encodeRegister h w q)) (right := encodeRegister h w p)
        (fun i hi => by simp [joinBits,hi])
      simp [decodeRegister,encodeRegister,unpack_header (by decide : 3 < 4) indices.1 indices.2.1,
        drop_join,l,ihm depth.1 indices.2.2.1,ihn depth.2 indices.2.2.2]


/-- Mark a register precisely when it decodes to a rejected selector. -/
def markedRegister (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (h w : Nat) (bits : DLDS.Search.Circuit.Bits) : Bool :=
  match decodeRegister h w bits with
  | none => false
  | some s => !selectorTest productionList d s

/-- No register contents mark a graph valid for the supplied table. -/
theorem valid_register_clear_with {productionList d h w} (valid : DLDS.Flow.ValidWith productionList d) (bits : DLDS.Search.Circuit.Bits) :
    markedRegister productionList d h w bits = false := by
  unfold markedRegister
  split <;> simp [valid_selectors_pass valid]

/-- Every fitting rejected selector marks its own encoding. -/
theorem failing_selector_marked_register {s : Selector} {h w productionList d}
    (depth : s.height ≤ h) (ids : s.IndicesBelow (2^w)) (fails : selectorTest productionList d s = false) :
    markedRegister productionList d h w (encodeRegister h w s) = true := by
  simp [markedRegister,decode_encode_register depth ids,fails]

/-- Widening the bound on indices preserves the range condition at every occurrence. -/
theorem indices_mono {s : Selector} {a b : Nat} (h : s.IndicesBelow a) (le : a ≤ b) : s.IndicesBelow b := by
  induction s with
  | hyp => exact ⟨h.1.trans_le le,h.2.trans_le le⟩
  | intro _ _ _ ih => exact ⟨h.1.trans_le le,h.2.1.trans_le le,ih h.2.2⟩
  | elim _ _ _ _ ihm ihn => exact ⟨h.1.trans_le le,h.2.1.trans_le le,ihm h.2.2.1,ihn h.2.2.2⟩

/-- In the domain with unit levels and an inhabited root at every terminal vertex, invalidity has a marked register witness. -/
theorem invalid_iff_marked_with {productionList d w}
    (domain : DLDS.Flow.Domain d) (levels : DLDS.Flow.UnitLevels d)
    (roots : ∀ v ∈ d.NODES, (Graph.neighborhood.outgoing v d).isEmpty = true → ∃ s r, run productionList d s = some (v,r))
    (fits : indexBound productionList ≤ 2^w) :
    ¬ DLDS.Flow.ValidWith productionList d ↔ ∃ bits, markedRegister productionList d (stdFuel d) w bits = true := by
  constructor
  · intro invalid
    have fails : ∃ s, selectorTest productionList d s = false := by
      by_contra! pass
      exact invalid ((valid_iff_selectors ..).mpr ⟨domain,levels,roots,fun s => by simpa using pass s⟩)
    obtain ⟨s,hs,fail⟩ := failing_selector_bounded domain fails
    obtain ⟨v,r,hr,_⟩ := selectorTest_false_iff.mp fail
    exact ⟨_, failing_selector_marked_register hs
      (indices_mono (run_indices_bounded (productionList := productionList) (d := d) (s := s) (by simp [hr])) fits) fail⟩
  · rintro ⟨bits,marked⟩ valid
    simp [valid_register_clear_with valid] at marked

end DLDS.Search.SelectorRegister
