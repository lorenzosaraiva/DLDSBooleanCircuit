import DLDS.ProofSearch.GridSearch.Bounds

 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Search.Circuit

def SymbolicStep.SizeBound {n K scope : Nat} (step : SymbolicStep n K scope) (B : Nat) : Prop :=
  (∀ i, (step.slots i).SizeBound B) ∧ step.error.size ≤ B

theorem guarded_slot_bound {n K scope : Nat}
    (valid target killed : Expr scope) (out prior : Slot n (Expr scope))
    (hv : valid.size ≤ validityBound n K) (ht : target.size ≤ _root_.DLDS.selectorFieldBound n K)
    (hk : killed.size ≤ 4+2*_root_.DLDS.selectorFieldBound n K)
    (ho : out.SizeBound (dependencyBound n K)) (hold : prior.SizeBound 1) :
    (chooseSlot (.conj valid target) out
      (chooseSlot (.conj valid killed) absent prior)).SizeBound (stepBound n K) := by
  have erase := size_chooseSlot (.conj valid killed) absent prior
    (1+validityBound n K+(4+2*_root_.DLDS.selectorFieldBound n K)) 1 1
    (by simp only [Expr.size]; omega) size_absent hold
  have both := size_chooseSlot (.conj valid target) out _
    (1+validityBound n K+_root_.DLDS.selectorFieldBound n K) (dependencyBound n K) _
    (by simp only [Expr.size]; omega) ho erase
  apply both.mono
  unfold stepBound
  omega

theorem single_slot_bound {n K scope : Nat} (valid target : Expr scope)
    (out prior : Slot n (Expr scope))
    (hv : valid.size ≤ validityBound n K) (ht : target.size ≤ _root_.DLDS.selectorFieldBound n K)
    (ho : out.SizeBound (dependencyBound n K)) (hold : prior.SizeBound 1) :
    (chooseSlot (.conj valid target) out prior).SizeBound (stepBound n K) := by
  have one := size_chooseSlot (.conj valid target) out prior
    (1+validityBound n K+_root_.DLDS.selectorFieldBound n K) (dependencyBound n K) 1
    (by simp only [Expr.size]; omega) ho hold
  apply one.mono
  unfold stepBound
  omega

theorem operation_sizes {n K scope : Nat}
    (fs : List Formula) (length : fs.length = n)
    (source minor target : Fin K → Expr scope)
    (antecedent conclusion : Fin n → Expr scope)
    (slots : Fin K → Slot n (Expr scope))
    (hs : ∀ i, (source i).size ≤ _root_.DLDS.selectorFieldBound n K)
    (hn : ∀ i, (minor i).size ≤ _root_.DLDS.selectorFieldBound n K)
    (ht : ∀ i, (target i).size ≤ _root_.DLDS.selectorFieldBound n K)
    (ha : ∀ i, (antecedent i).size ≤ _root_.DLDS.selectorFieldBound n K)
    (hc : ∀ i, (conclusion i).size ≤ _root_.DLDS.selectorFieldBound n K)
    (bound : ∀ i, (slots i).SizeBound 1) :
    (stopStep source slots).SizeBound (stepBound n K) ∧
    (moveStep source target slots).SizeBound (stepBound n K) ∧
    (forkStep source target slots).SizeBound (stepBound n K) ∧
    (introStep fs source target (length.symm ▸ antecedent) (length.symm ▸ conclusion)
      (length.symm ▸ slots)).SizeBound (stepBound n K) ∧
    (elimStep fs source minor target (length.symm ▸ conclusion)
      (length.symm ▸ slots)).SizeBound (stepBound n K) := by
  subst n
  have sourceBounds := size_selectSlot source slots _ 1 hs bound
  have minorBounds := size_selectSlot minor slots _ 1 hn bound
  have targetBounds := size_selectSlot target slots _ 1 ht bound
  have sourceSize : (selectSlot source slots).SizeBound (selectionBound fs.length K) := by
    simpa [selectionBound, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using sourceBounds
  have minorSize : (selectSlot minor slots).SizeBound (selectionBound fs.length K) := by
    simpa [selectionBound, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using minorBounds
  have targetSize : (selectSlot target slots).SizeBound (selectionBound fs.length K) := by
    simpa [selectionBound, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using targetBounds
  have eqST : (equivalent source target).size ≤ equalityBound fs.length K := by
    simpa [equivalent, equalityBound, two_mul, Nat.add_assoc] using size_lookup source target _ _ hs ht
  have eqNT : (equivalent minor target).size ≤ equalityBound fs.length K := by
    simpa [equivalent, equalityBound, two_mul, Nat.add_assoc] using size_lookup minor target _ _ hn ht
  have eqSN : (equivalent source minor).size ≤ equalityBound fs.length K := by
    simpa [equivalent, equalityBound, two_mul, Nat.add_assoc] using size_lookup source minor _ _ hs hn
  have inputF : _root_.DLDS.selectorFieldBound fs.length K ≤ relationInputBound fs.length K := by unfold relationInputBound; omega
  have inputS : selectionBound fs.length K ≤ relationInputBound fs.length K := by unfold relationInputBound; omega
  have introShape := size_relation conclusion antecedent (selectSlot source slots).formula
    (fun c a p => decide (fs.get c = fs.get a >> fs.get p)) (relationInputBound fs.length K)
    (fun i => (hc i).trans inputF) (fun i => (ha i).trans inputF)
    (fun i => (sourceSize.2.1 i).trans inputS)
  have elimShape := size_relation (selectSlot source slots).formula (selectSlot minor slots).formula conclusion
    (fun m p c => decide (fs.get m = fs.get p >> fs.get c)) (relationInputBound fs.length K)
    (fun i => (sourceSize.2.1 i).trans inputS) (fun i => (minorSize.2.1 i).trans inputS)
    (fun i => (hc i).trans inputF)
  change _ ≤ relationBound fs.length K at introShape elimShape
  have s := sourceSize.1
  have m := minorSize.1
  have t := targetSize.1
  have inD : selectionBound fs.length K ≤ dependencyBound fs.length K := by unfold dependencyBound; omega
  have oneD : 1 ≤ dependencyBound fs.length K := by unfold dependencyBound; omega
  have errorSmall (e : Expr scope) (h : e.size ≤ validityBound fs.length K) :
      (Expr.neg e).size ≤ stepBound fs.length K := by simp only [Expr.size]; unfold stepBound; omega
  have stopValid : (selectSlot source slots).live.size ≤ validityBound fs.length K := by
    unfold validityBound operationBound; omega
  have moveValid :
      (Expr.conj (selectSlot source slots).live
        ((equivalent source target).disj (.neg (selectSlot target slots).live))).size ≤ validityBound fs.length K := by
    simp only [Expr.size, size_disj]
    unfold validityBound operationBound
    omega
  have forkValid :
      (Expr.conj (selectSlot source slots).live
        (.conj (.neg (equivalent source target)) (.neg (selectSlot target slots).live))).size ≤ validityBound fs.length K := by
    simp only [Expr.size]
    unfold validityBound operationBound
    omega
  have introValid :
      (Expr.conj (selectSlot source slots).live
        (.conj (relation conclusion antecedent (selectSlot source slots).formula
          (fun c a p => decide (fs.get c = fs.get a >> fs.get p)))
          ((equivalent source target).disj (.neg (selectSlot target slots).live)))).size ≤ validityBound fs.length K := by
    simp only [Expr.size, size_disj]
    unfold validityBound operationBound
    omega
  have elimValid :
      (Expr.conj (selectSlot source slots).live
        (.conj (selectSlot minor slots).live (.conj (.neg (equivalent source minor))
          (.conj (relation (selectSlot source slots).formula (selectSlot minor slots).formula conclusion
            (fun m p c => decide (fs.get m = fs.get p >> fs.get c)))
            (((equivalent source target).disj (equivalent minor target)).disj
              (.neg (selectSlot target slots).live)))))).size ≤ validityBound fs.length K := by
    simp only [Expr.size, size_disj]
    unfold validityBound operationBound
    omega
  have introOut : (⟨Expr.constant true, conclusion, fun i =>
      Expr.conj ((selectSlot source slots).dependency i)
        (.neg (lookup antecedent (fun a => .constant (decide (fs.get i = fs.get a)))))⟩ :
      Slot fs.length (Expr scope)).SizeBound (dependencyBound fs.length K) := by
    refine ⟨oneD, ?_, ?_⟩
    · intro i; have := hc i; dsimp only; unfold dependencyBound; omega
    · intro i
      have dep := sourceSize.2.2 i
      have look := size_lookup antecedent (fun a => Expr.constant (decide (fs.get i = fs.get a)))
        (_root_.DLDS.selectorFieldBound fs.length K) 1 ha (by intro a; rfl)
      simp only [show 5+_root_.DLDS.selectorFieldBound fs.length K+1 = 6+_root_.DLDS.selectorFieldBound fs.length K by omega] at look
      simp only [Expr.size]
      unfold dependencyBound
      omega
  have elimOut : (⟨Expr.constant true, conclusion, fun i =>
      ((selectSlot source slots).dependency i).disj ((selectSlot minor slots).dependency i)⟩ :
      Slot fs.length (Expr scope)).SizeBound (dependencyBound fs.length K) := by
    refine ⟨oneD, ?_, ?_⟩
    · intro i; have := hc i; dsimp only; unfold dependencyBound; omega
    · intro i
      have left := sourceSize.2.2 i
      have right := minorSize.2.2 i
      rw [size_disj]
      unfold dependencyBound
      omega
  refine ⟨⟨?_, errorSmall _ stopValid⟩, ⟨?_, errorSmall _ moveValid⟩,
    ⟨?_, errorSmall _ forkValid⟩, ⟨?_, errorSmall _ introValid⟩,
    ⟨?_, errorSmall _ elimValid⟩⟩
  · intro i
    exact single_slot_bound _ _ _ _ stopValid (hs i) (size_absent.mono oneD) (bound i)
  · intro i
    exact guarded_slot_bound _ _ _ _ _ moveValid (ht i) (by have := hs i; omega)
      (sourceSize.mono inD) (bound i)
  · intro i
    exact single_slot_bound _ _ _ _ forkValid (ht i) (sourceSize.mono inD) (bound i)
  · intro i
    exact guarded_slot_bound _ _ _ _ _ introValid (ht i) (by have := hs i; omega) introOut (bound i)
  · intro i
    exact guarded_slot_bound _ _ _ _ _ elimValid (ht i)
      (by rw [size_disj]; have := hs i; have := hn i; omega) elimOut (bound i)

end DLDS.ProofSearch.GridSearch
