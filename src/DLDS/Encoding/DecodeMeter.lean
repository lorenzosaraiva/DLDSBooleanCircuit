import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import DLDS.Encoding.DecodeSpan

 

namespace DLDS.Encoding.BitCost.Decode

variable {α β : Type} {ca : Codec α} {cb : Codec β} {c : Codec α}

structure Meter (c : Codec α) where
  run : Bits → Option (α × Bits) × Nat
  result : ∀ bs, (run bs).1 = c.parse bs
  span : Span c
  budget : Nat → Nat
  bound : ∀ N bs, bs.length ≤ N → (run bs).2 ≤ budget N

def natRun : Bits → Option (Nat × Bits) × Nat
  | false::rest => (some (0,rest),8)
  | true::b::rest =>
    let p := natRun rest
    match p.1 with
    | none => (none,p.2+8)
    | some (n,tail) => (some (Nat.bit b n,tail),p.2+8+2*(n.size+1))
  | _ => (none,8)

theorem natRun_result (bs : Bits) : (natRun bs).1 = readNat bs := by
  induction bs using DLDS.Encoding.BitCost.readNat.induct with
  | case1 rest => rfl
  | case2 b rest ih =>
    simp only [natRun,readNat,← ih]
    cases (natRun rest).1 <;> rfl
  | case3 bs h₁ h₂ =>
    cases bs with
    | nil => rfl
    | cons b bs =>
      cases b with
      | false => exact False.elim (h₁ bs rfl)
      | true =>
        cases bs with
        | nil => rfl
        | cons c cs => exact False.elim (h₂ c cs rfl)

theorem natRun_bound (bs : Bits) : (natRun bs).2 ≤ 16*(bs.length+1)^2 := by
  induction bs using DLDS.Encoding.BitCost.readNat.induct with
  | case1 rest => simp [natRun]; nlinarith [Nat.zero_le rest.length]
  | case2 b rest ih =>
    cases e : (natRun rest).1 with
    | none => simp only [natRun,e,List.length_cons]; ring_nf at ih ⊢; omega
    | some p =>
      rcases p with ⟨n,tail⟩
      have h := natural_span rest n tail (by simpa only [natRun_result] using e)
      rw [natural_length] at h
      simp only [natRun,e,List.length_cons]
      nlinarith
  | case3 bs h₁ h₂ =>
    cases bs with
    | nil => decide
    | cons b bs =>
      cases b with
      | false => exact False.elim (h₁ bs rfl)
      | true =>
        cases bs with
        | nil => decide
        | cons c cs => exact False.elim (h₂ c cs rfl)

/-- Measures natural-number parsing with a budget of 16 times the square of one more than the bitstring length. -/
def naturalMeter : Meter natural where
  run := natRun
  result := natRun_result
  span := natural_span
  budget N := 16*(N+1)^2
  bound N bs h := by have := natRun_bound bs; nlinarith

def booleanMeter : Meter boolean where
  run bs := (boolean.parse bs,8)
  result _ := rfl
  span := boolean_span
  budget _ := 8
  bound _ _ _ := Nat.le_refl _

def unitMeter : Meter unit where
  run bs := (some ((),bs),8)
  result _ := rfl
  span := unit_span
  budget _ := 8
  bound _ _ _ := Nat.le_refl _

def pairRun (a : Meter ca) (b : Meter cb) (bs : Bits) : Option ((α × β) × Bits) × Nat :=
  let p := a.run bs
  match p.1 with
  | none => (none,p.2+8)
  | some (x,mid) =>
    let q := b.run mid
    (q.1.map (fun (y,tail) => ((x,y),tail)),p.2+q.2+8)

theorem pairRun_result (a : Meter ca) (b : Meter cb) (bs : Bits) :
    (pairRun a b bs).1 = (pair ca cb).parse bs := by
  simp only [pairRun,pair,← a.result bs]
  cases (a.run bs).1 with
  | none => rfl
  | some p =>
    rcases p with ⟨x,mid⟩
    change (b.run mid).1.map (fun (y,tail) => ((x,y),tail)) =
      (cb.parse mid).bind (fun (y,tail) => some ((x,y),tail))
    rw [← b.result mid]
    cases (b.run mid).1 <;> rfl

/-- Runs the two component decoders in sequence and budgets the sum of their costs plus eight. -/
def pairMeter (a : Meter ca) (b : Meter cb) : Meter (pair ca cb) where
  run := pairRun a b
  result := pairRun_result a b
  span := pair_span _ _ a.span b.span
  budget N := a.budget N+b.budget N+8
  bound N bs h := by
    have ha := a.bound N bs h
    cases e : (a.run bs).1 with
    | none => simp only [pairRun,e]; omega
    | some p =>
      rcases p with ⟨x,mid⟩
      have hs := a.span bs x mid (by simpa only [a.result] using e)
      have hb := b.bound N mid (by omega)
      simp only [pairRun,e]
      omega

def mapRun (a : Meter c) (unpack : α → Option β) (charge : α → Nat)
    (bs : Bits) : Option (β × Bits) × Nat :=
  let p := a.run bs
  match p.1 with
  | none => (none,p.2+8)
  | some (x,rest) => ((unpack x).map (fun y => (y,rest)),p.2+charge x+8)

/-- Transports a decoding meter along the supplied packing and unpacking functions and charges the unpacking cost against its supplied budget. -/
def mapMeter (a : Meter c) (pack : β → α) (unpack : α → Option β)
    (inverse : ∀ x, unpack (pack x) = some x)
    (back : ∀ x y, unpack x = some y → pack y = x)
    (charge : α → Nat) (chargeBudget : Nat → Nat)
    (charged : ∀ N x, (c.encode x).length ≤ N → charge x ≤ chargeBudget N) :
    Meter (mapCodec c pack unpack inverse) where
  run := mapRun a unpack charge
  result bs := by
    simp only [mapRun,mapCodec,← a.result bs]
    cases (a.run bs).1 with
    | none => rfl
    | some p =>
      rcases p with ⟨x,rest⟩
      change (unpack x).map (fun y => (y,rest)) =
        (unpack x).bind (fun y => some (y,rest))
      cases unpack x <;> rfl
  span := map_span _ _ _ _ back a.span
  budget N := a.budget N+chargeBudget N+8
  bound N bs h := by
    have ha := a.bound N bs h
    cases e : (a.run bs).1 with
    | none => simp only [mapRun,e]; omega
    | some p =>
      rcases p with ⟨x,mid⟩
      have hs := a.span bs x mid (by simpa only [a.result] using e)
      have hc := charged N x (by omega)
      simp only [mapRun,e]
      omega

def sumRun (a : Meter ca) (b : Meter cb) : Bits → Option (Sum α β × Bits) × Nat
  | [] => (none,8)
  | false::bs =>
    let p := a.run bs
    (p.1.map (fun (x,rest) => (.inl x,rest)),p.2+8)
  | true::bs =>
    let p := b.run bs
    (p.1.map (fun (x,rest) => (.inr x,rest)),p.2+8)

/-- Reads a Boolean tag and runs the corresponding summand decoder, with budget equal to the sum of the component budgets plus eight. -/
def sumMeter (a : Meter ca) (b : Meter cb) : Meter (sum ca cb) where
  run := sumRun a b
  result bs := by cases bs with
    | nil => rfl
    | cons tag bs => cases tag <;> simp [sumRun,sum,a.result,b.result]
  span := sum_span _ _ a.span b.span
  budget N := a.budget N+b.budget N+8
  bound N bs h := by
    cases bs with
    | nil => simp [sumRun]
    | cons tag bs =>
      have ha := a.bound N bs (by simpa using Nat.le_of_succ_le h)
      have hb := b.bound N bs (by simpa using Nat.le_of_succ_le h)
      cases tag <;> simp only [sumRun] <;> omega

end DLDS.Encoding.BitCost.Decode
