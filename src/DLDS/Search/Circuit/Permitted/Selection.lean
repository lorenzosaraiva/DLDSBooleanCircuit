import DLDS.Search.Circuit.Permitted.Components

 

namespace DLDS.Search.Circuit.Permitted

def selector {n w : Nat} (wires : Fin w → Fin n) (key : Nat) : Expr n :=
  equalConstant wires (fun i => (BitVec.ofNat w key).getLsbD i)

theorem selector_correct {n w : Nat} (wires : Fin w → Fin n) (key : Nat) (value : Fin (2^w))
    (bound : key < 2^w) (state : Bits)
    (encoded : ∀ i, state (wires i) = (BitVec.ofNat w value.val).getLsbD i) :
    (selector wires key).value state = decide (value.val = key) := by
  rw [selector,equalConstant_value]
  apply Bool.eq_iff_iff.mpr
  simp only [List.all_eq_true,List.mem_finRange,true_implies,beq_iff_eq,decide_eq_true_eq,encoded]
  constructor
  · intro same
    have bits : BitVec.ofNat w value.val = BitVec.ofNat w key :=
      BitVec.eq_of_getLsbD_eq (fun i hi => same ⟨i,hi⟩)
    have values := congrArg BitVec.toNat bits
    simpa [Nat.mod_eq_of_lt bound,Nat.mod_eq_of_lt value.isLt] using values
  · rintro rfl i
    rfl

def selectComponent {n w : Nat} (wires : Fin w → Fin n) (entries : List (Component n)) : Component n :=
  DLDS.Search.Circuit.Permitted.Component.any (List.ofFn fun i : Fin entries.length =>
    (DLDS.Search.Circuit.Permitted.Component.ofExpr (selector wires i.val)).and (entries[i]))

def selectedFlag (values : List Bool) (index : Nat) : Bool := values.getD index false

theorem selectComponent_correct {n w : Nat} (wires : Fin w → Fin n)
    (entries : List (Component n)) (values : List Bool) (state : Bits) (index : Fin (2^w))
    (lengths : values.length = entries.length) (capacity : entries.length ≤ 2^w)
    (encoded : ∀ i, state (wires i) = (BitVec.ofNat w index.val).getLsbD i)
    (correct : ∀ i : Fin entries.length, index.val = i.val →
      (entries[i]).Correct state (values[i.val]'(by omega))) :
    (selectComponent wires entries).Correct state (selectedFlag values index.val) := by
  let flags := List.ofFn fun i : Fin entries.length => decide (index.val=i.val) && values[i.val]'(by omega)
  have good : (selectComponent wires entries).Correct state (flags.any id) := by
    apply DLDS.Search.Circuit.Permitted.Component.any_correct
    apply List.forall₂_of_length_eq_of_get (by simp [flags])
    intro j hj hk
    have jb : j < entries.length := by simpa using hj
    dsimp [flags]
    simp only [List.get_eq_getElem,List.getElem_ofFn]
    have h := DLDS.Search.Circuit.Permitted.Component.ofExpr_correct (selector wires j) state
    rw [selector_correct wires j index (lt_of_lt_of_le jb capacity) state encoded] at h
    by_cases same : index.val = j
    · exact DLDS.Search.Circuit.Permitted.Component.combine_correct _ _ _ _ (fun _ _ _ => rfl) state _ _ h (correct ⟨j,jb⟩ same)
    · have h' : (DLDS.Search.Circuit.Permitted.Component.ofExpr (selector wires j)).Correct state false := by simpa [same] using h
      simpa [same] using DLDS.Search.Circuit.Permitted.Component.and_false _ entries[j] state h'
  have equal : flags.any id = selectedFlag values index.val := by
    apply Bool.eq_iff_iff.mpr
    by_cases inside : index.val < values.length
    · simp only [flags,List.any_eq_true,List.mem_ofFn,selectedFlag,List.getD_eq_getElem?_getD,
        List.getElem?_eq_getElem inside,Option.getD_some]
      constructor
      · rintro ⟨b,⟨i,rfl⟩,yes⟩
        have parts : decide (index.val=i.val) = true ∧ values[i.val]'(by omega) = true := by simpa using yes
        have same := of_decide_eq_true parts.1
        simpa [← same] using parts.2
      · intro yes
        refine ⟨true,⟨⟨index.val,by omega⟩,?_⟩,rfl⟩
        simp [yes]
    · have out : entries.length ≤ index.val := by omega
      simp [flags,selectedFlag,List.getD_eq_getElem?_getD,List.getElem?_eq_none (by omega : values.length ≤ index.val),
        show ∀ i : Fin entries.length, index.val ≠ i.val by intro i; have := i.isLt; omega]
  rw [equal] at good
  exact good

end DLDS.Search.Circuit.Permitted
