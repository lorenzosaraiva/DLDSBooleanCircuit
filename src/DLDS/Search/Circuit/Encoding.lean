import DLDS.Search.Circuit.ReversibleGates
import DLDS.Size.Bits.ResidualSuffixes

 

open DLDS.Flow.Routes

namespace DLDS.Search.Circuit

set_option maxHeartbeats 4000000

structure Slot (formulas indexBits : Nat) where
  occupied : Bool
  dependency : Fin formulas → Bool
  residual : BitVec indexBits

def decodeMask {F : Nat} (basis : Fin F → Formula) (mask : Fin F → Bool) : Dep :=
  _root_.DLDS.Flow.normalizeDep ((List.finRange F).filterMap fun i => if mask i then some (basis i) else none)

def encodeRoute {F I : Nat} (basis : Fin F → Formula) (words : List ColourPath) (route : _root_.DLDS.Flow.Routes.Route) : Slot F I :=
  ⟨true, (fun i => decide (basis i ∈ route.1)), BitVec.ofNat I (([] :: words).idxOf route.2)⟩

def blankSlot (F I : Nat) : Slot F I := ⟨false, fun _ => false, 0⟩

def decodeSlot {F I : Nat} (basis : Fin F → Formula) (words : List ColourPath)
    (slot : Slot F I) : Option _root_.DLDS.Flow.Routes.Route :=
  if slot.occupied then some (decodeMask basis slot.dependency, ([] :: words).getD slot.residual.toNat []) else none

def RouteFits {F : Nat} (basis : Fin F → Formula) (words : List ColourPath) (route : _root_.DLDS.Flow.Routes.Route) : Prop :=
  CanonicalDep route.1 ∧ (∀ formula ∈ route.1, ∃ i, basis i = formula) ∧ route.2 ∈ [] :: words

def ProfileFits {F : Nat} (R I : Nat) (basis : Fin F → Formula) (words : List ColourPath)
    (profile : List _root_.DLDS.Flow.Routes.Route) : Prop :=
  profile.length ≤ R ∧ ([] :: words).length ≤ 2 ^ I ∧ ∀ route ∈ profile, RouteFits basis words route

theorem decodeMask_encode {F : Nat} (basis : Fin F → Formula) (dependency : Dep)
    (canonical : CanonicalDep dependency) (supported : ∀ f ∈ dependency, ∃ i, basis i = f) :
    decodeMask basis (fun i => decide (basis i ∈ dependency)) = dependency := by
  apply canonicalDep_eq_of_depSetEq (normalizeDep_canonical _) canonical
  apply (depSetEq_eq_true_iff _ _).mpr
  intro f
  simp only [decodeMask, mem_normalizeDep, List.mem_filterMap]
  constructor
  · rintro ⟨i, _, member⟩
    split at member
    · cases member
      exact of_decide_eq_true (by assumption)
    · contradiction
  · intro member
    obtain ⟨i, equal⟩ := supported f member
    exact ⟨i, List.mem_finRange i, by simp [equal, member]⟩

theorem residual_index_bound {I : Nat} (words : List ColourPath) (word : ColourPath)
    (contained : word ∈ [] :: words) (capacity : ([] :: words).length ≤ 2 ^ I) :
    ([] :: words).idxOf word < 2 ^ I := (List.idxOf_lt_length_of_mem contained).trans_le capacity

theorem decodeRoute_encode {F I : Nat} (basis : Fin F → Formula) (words : List ColourPath)
    (route : _root_.DLDS.Flow.Routes.Route) (fits : RouteFits basis words route) (capacity : ([] :: words).length ≤ 2 ^ I) :
    decodeSlot basis words (encodeRoute (I := I) basis words route) = some route := by
  have mask := decodeMask_encode basis route.1 fits.1 fits.2.1
  have index := residual_index_bound (I := I) words route.2 fits.2.2 capacity
  simp only [decodeSlot, encodeRoute, mask, Bool.true_eq, ite_true, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt index]
  have word : ([] :: words).getD (([] :: words).idxOf route.2) [] = route.2 := by
    rw [List.getD_eq_getElem?_getD, List.getElem?_idxOf fits.2.2]
    rfl
  rw [word]

/-- Encodes the routes of a profile in order and pads the remaining slots with blank entries to obtain exactly the prescribed length. -/
def encodeProfile {F : Nat} (R I : Nat) (basis : Fin F → Formula) (words : List ColourPath)
    (profile : List _root_.DLDS.Flow.Routes.Route) (fits : profile.length ≤ R) : List.Vector (Slot F I) R :=
  ⟨profile.map (encodeRoute basis words) ++ List.replicate (R - profile.length) (blankSlot F I), by
    simp only [List.length_append, List.length_map, List.length_replicate]
    omega⟩


def graphWords (d : Graph) : List ColourPath :=
  d.PATHS.flatMap (fun a => DLDS.Flow.FlowSize.nonemptySuffixes a.COLOURS)

theorem graph_words_length (d : Graph) : (graphWords d).length = DLDS.Flow.FlowSize.wordTotal d := by
  have := DLDS.Flow.FlowSize.residuals_length d
  change (graphWords d).length + 1 = 1 + DLDS.Flow.FlowSize.wordTotal d at this
  omega


def Slot.bit {F I : Nat} (slot : Slot F I) : Fin (1 + (F + I)) → Bool :=
  Fin.addCases (fun _ => slot.occupied) (Fin.addCases slot.dependency (fun i => slot.residual.getLsbD i.val))

def inputWire {R F I : Nat} (slot : Fin R) (offset : Fin (1 + (F + I))) : Fin (R * (1 + (F + I))) :=
  finProdFinEquiv (slot, offset)

def inputState {R F I : Nat} (code : List.Vector (Slot F I) R) : Bits := fun wire =>
  if inside : wire < R * (1 + (F + I)) then
    let address := finProdFinEquiv.symm (⟨wire, inside⟩ : Fin (R * (1 + (F + I))))
    (code.get address.1).bit address.2
  else false

theorem inputState_wire {R F I : Nat} (code : List.Vector (Slot F I) R)
    (slot : Fin R) (offset : Fin (1 + (F + I))) :
    inputState code (inputWire slot offset).val = (code.get slot).bit offset := by
  unfold inputState
  rw [dif_pos (inputWire slot offset).isLt]
  change (code.get (finProdFinEquiv.symm (finProdFinEquiv (slot, offset))).1).bit
    (finProdFinEquiv.symm (finProdFinEquiv (slot, offset))).2 = _
  rw [Equiv.symm_apply_apply]


end DLDS.Search.Circuit
