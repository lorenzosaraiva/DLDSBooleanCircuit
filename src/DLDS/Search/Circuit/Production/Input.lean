import DLDS.Search.Circuit.Production.Streams

 

open DLDS.Flow.Routes
namespace DLDS.Search.Circuit

set_option maxHeartbeats 16000000
set_option maxRecDepth 20000


def matrixWire {M R F I : Nat} (profile : Fin M) (slot : Fin R) (offset : Fin (1 + (F + I))) :
    Fin (M * (R * (1 + (F + I)))) := finProdFinEquiv (profile, inputWire slot offset)

def matrixState {M R F I : Nat} (codes : Fin M → List.Vector (Slot F I) R) : Bits := fun wire =>
  if bounded : wire < M * (R * (1 + (F + I))) then
    let address := finProdFinEquiv.symm ⟨wire, bounded⟩
    inputState (codes address.1) address.2.val
  else false

theorem matrixState_wire {M R F I : Nat} (codes : Fin M → List.Vector (Slot F I) R)
    (profile : Fin M) (slot : Fin R) (offset : Fin (1 + (F + I))) :
    matrixState codes (matrixWire profile slot offset).val = ((codes profile).get slot).bit offset := by
  simp only [matrixState, dif_pos (matrixWire profile slot offset).isLt]
  change inputState (codes (finProdFinEquiv.symm (finProdFinEquiv (profile, inputWire slot offset))).1)
    (finProdFinEquiv.symm (finProdFinEquiv (profile, inputWire slot offset))).2.val = _
  rw [Equiv.symm_apply_apply]
  exact inputState_wire _ _ _


def profileRouteSlots (M R F I : Nat) (profile : Fin M) :
    List (RouteSlot (M * (R * (1 + (F + I)))) (1 + (F + I))) :=
  (List.finRange R).map fun slot =>
    ⟨.bit (matrixWire profile slot (occupiedOffset F I)), fun offset => .bit (matrixWire profile slot offset)⟩

def slotConstant {n F I : Nat} (slot : Slot F I) : RouteSlot n (1 + (F + I)) :=
  ⟨.constant slot.occupied, fun i => .constant (slot.bit i)⟩

theorem encoded_slots {n F I : Nat} (R : Nat) (basis : Fin F → Formula) (words : List ColourPath)
    (routes : List _root_.DLDS.Flow.Routes.Route) (fits : ProfileFits R I basis words routes) (state : Bits) :
    Encodes basis words state ((encodeProfile R I basis words routes fits.1).toList.map (slotConstant (n := n))) routes := by
  have front : Encodes basis words state
      (routes.map (fun r => slotConstant (n := n) (encodeRoute (I := I) basis words r))) routes :=
    constants_encode basis words routes state fits.2.2
  have back : Encodes basis words state
      ((List.replicate (R - routes.length) (blankSlot F I)).map (slotConstant (n := n))) [] := by
    apply Encodes.inactive_all
    intro e member
    simp only [List.map_replicate, List.mem_replicate] at member
    rcases member with ⟨_, rfl⟩
    rfl
  simpa only [encodeProfile, List.Vector.toList_mk, List.map_append, List.map_map,
    Function.comp_def, List.append_nil] using front.append back

theorem profileRouteSlots_values {M R F I : Nat} (codes : Fin M → List.Vector (Slot F I) R)
    (profile : Fin M) :
    (profileRouteSlots M R F I profile).map (fun e => e.value (matrixState codes)) =
      ((codes profile).toList.map (slotConstant (n := M * (R * (1 + (F + I)))))).map
        (fun e => e.value (matrixState codes)) := by
  have slots : (List.finRange R).map (codes profile).get = (codes profile).toList := by
    obtain ⟨values, rfl⟩ := codes profile
    exact List.map_get_finRange values
  rw [← slots]
  simp only [profileRouteSlots, List.map_map, Function.comp_def, RouteSlot.value, Expr.value, matrixState_wire]
  apply List.map_congr_left
  intro slot _
  simp only [slotConstant, RouteSlot.value, Expr.value, Slot.bit, occupiedOffset, Fin.addCases_left]


end DLDS.Search.Circuit
