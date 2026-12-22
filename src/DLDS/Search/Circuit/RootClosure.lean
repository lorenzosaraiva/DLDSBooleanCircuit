import DLDS.Search.Circuit.Encoding

 

open DLDS.Flow.Routes

namespace DLDS.Search.Circuit

set_option maxHeartbeats 5000000


def profileCheck (profile : List _root_.DLDS.Flow.Routes.Route) : Bool :=
  !profile.isEmpty && profile.all (fun route => route.1.isEmpty && route.2.isEmpty)

theorem mask_zero_encode {F : Nat} (basis : Fin F → Formula) (dependency : Dep)
    (supported : ∀ f ∈ dependency, ∃ i, basis i = f) :
    (List.finRange F).all (fun i => !decide (basis i ∈ dependency)) = dependency.isEmpty := by
  apply Bool.eq_iff_iff.mpr
  simp only [List.all_eq_true, List.mem_finRange, true_implies, Bool.not_eq_true',
    decide_eq_false_iff_not, List.isEmpty_iff]
  constructor
  · intro absent
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro f member
    obtain ⟨i, equal⟩ := supported f member
    exact absent i (equal ▸ member)
  · rintro rfl
    simp

theorem bitvec_zero_test {I : Nat} (value : BitVec I) :
    (List.finRange I).all (fun i => !value.getLsbD i.val) = decide (value.toNat = 0) := by
  apply Bool.eq_iff_iff.mpr
  simp only [decide_eq_true_eq]
  constructor
  · intro allZero
    have zero : value = 0 := BitVec.eq_of_getLsbD_eq (fun i hi => by
      have h := List.all_eq_true.mp allZero ⟨i, hi⟩ (List.mem_finRange _)
      simpa using h)
    simp [zero]
  · intro allZero
    have zero : value = 0 := BitVec.eq_of_toNat_eq (by simpa using allZero)
    simp [zero]

theorem residual_zero_encode {I : Nat} (words : List ColourPath) (word : ColourPath)
    (member : word ∈ [] :: words) (capacity : ([] :: words).length ≤ 2 ^ I) :
    (List.finRange I).all (fun i => !(BitVec.ofNat I (([] :: words).idxOf word)).getLsbD i.val) =
      word.isEmpty := by
  rw [bitvec_zero_test]
  have index := residual_index_bound (I := I) words word member capacity
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt index]
  apply Bool.eq_iff_iff.mpr
  simp only [decide_eq_true_eq, List.isEmpty_iff]
  constructor
  · intro atZero
    have lookup := List.getElem?_idxOf member
    rw [atZero] at lookup
    simpa using lookup.symm
  · rintro rfl
    simp


def occupiedOffset (F I : Nat) : Fin (1 + (F + I)) := Fin.castAdd (F + I) (0 : Fin 1)
def dependencyOffset {F : Nat} (I : Nat) (i : Fin F) : Fin (1 + (F + I)) := Fin.natAdd 1 (Fin.castAdd I i)
def residualOffset (F : Nat) {I : Nat} (i : Fin I) : Fin (1 + (F + I)) := Fin.natAdd 1 (Fin.natAdd F i)


end DLDS.Search.Circuit
