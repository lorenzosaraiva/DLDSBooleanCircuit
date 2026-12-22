import DLDS.Encoding.DecodeMeter

 

namespace DLDS.Encoding.BitCost.Decode

variable {α : Type} {c : Codec α}

/-- Counter dispatch/decrement plus list, option and result construction. The size of the binary counter is charged even if the next element fails. -/
def counterCharge (n : Nat) : Nat := 8+2*(n.size+1)

def readNRun (a : Meter c) : Nat → Bits → Option (List α × Bits) × Nat
  | 0,bs => (some ([],bs),8)
  | n+1,bs =>
    let p := a.run bs
    match p.1 with
    | none => (none,p.2+counterCharge (n+1))
    | some (x,mid) =>
      let q := readNRun a n mid
      (q.1.map (fun (xs,rest) => (x::xs,rest)),p.2+q.2+counterCharge (n+1))

theorem readNRun_result (a : Meter c) (n : Nat) (bs : Bits) :
    (readNRun a n bs).1 = readN c n bs := by
  induction n generalizing bs with
  | zero => rfl
  | succ n ih =>
    simp only [readNRun,readN,← a.result bs]
    cases (a.run bs).1 with
    | none => rfl
    | some p =>
      rcases p with ⟨x,mid⟩
      change (readNRun a n mid).1.map (fun (xs,rest) => (x::xs,rest)) =
        (readN c n mid).bind (fun (xs,rest) => some (x::xs,rest))
      rw [← ih mid]
      cases (readNRun a n mid).1 <;> rfl

theorem readNRun_bound (a : Meter c) (positive : Positive c) (N n : Nat)
    (bs : Bits) (counter : n.size ≤ N) (input : bs.length ≤ N) :
    (readNRun a n bs).2 ≤ (bs.length+1)*(a.budget N+8+2*(N+1)) := by
  induction n generalizing bs with
  | zero => simp only [readNRun]; nlinarith
  | succ n ih =>
    have ha := a.bound N bs input
    have small : n.size ≤ N := (Nat.size_le_size (Nat.le_succ n)).trans counter
    have charge : counterCharge (n+1) ≤ 8+2*(N+1) := by unfold counterCharge; omega
    cases e : (a.run bs).1 with
    | none => simp only [readNRun,e]; nlinarith
    | some p =>
      rcases p with ⟨x,mid⟩
      have progress := positive_progress c a.span positive bs x mid
        (by simpa only [a.result] using e)
      have hb := ih mid small (by omega)
      simp only [readNRun,e]
      nlinarith

def listRun (a : Meter c) (bs : Bits) : Option (List α × Bits) × Nat :=
  let p := natRun bs
  match p.1 with
  | none => (none,p.2+8)
  | some (n,mid) =>
    let q := readNRun a n mid
    (q.1,p.2+q.2+8)

/-- Runs the list decoder with the supplied element meter and uses the positivity of the element codec to bound the work by the displayed budget. -/
def listMeter (a : Meter c) (positive : Positive c) : Meter (list c) where
  run := listRun a
  result bs := by
    simp only [listRun,list,natural,← natRun_result bs]
    cases (natRun bs).1 with
    | none => rfl
    | some p => exact readNRun_result a p.1 p.2
  span := list_span c a.span
  budget N := 16*(N+1)^2+(N+1)*(a.budget N+8+2*(N+1))+8
  bound N bs h := by
    have hn := naturalMeter.bound N bs h
    change (natRun bs).2 ≤ 16*(N+1)^2 at hn
    cases e : (natRun bs).1 with
    | none => simp only [listRun,e]; nlinarith
    | some p =>
      rcases p with ⟨n,mid⟩
      have hs := natural_span bs n mid (by simpa only [natRun_result] using e)
      rw [natural_length] at hs
      have hr := readNRun_bound a positive N n mid (by omega) (by omega)
      simp only [listRun,e]
      nlinarith

theorem natural_positive : Positive natural := by intro n; rw [natural_length]; omega
theorem list_positive (c : Codec α) : Positive (list c) := by
  intro xs
  rw [list_length]
  omega
theorem sum_positive (a : Codec α) (b : Codec β) : Positive (sum a b) := by
  intro x; cases x <;> simp [sum]
theorem pair_positive_left (a : Codec α) (b : Codec β) (h : Positive a) :
    Positive (pair a b) := by
  intro p; have := h p.1; simp only [pair,List.length_append]; omega
theorem map_positive (c : Codec α) (pack : β → α) (unpack : α → Option β)
    (inv : ∀ x, unpack (pack x) = some x) (h : Positive c) :
    Positive (mapCodec c pack unpack inv) := fun x => h (pack x)


end DLDS.Encoding.BitCost.Decode
