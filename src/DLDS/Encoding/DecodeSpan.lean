import DLDS.Encoding.Bit

 

namespace DLDS.Encoding.BitCost.Decode

def Span (c : Codec α) : Prop := ∀ bs x rest,
  c.parse bs = some (x,rest) → (c.encode x).length + rest.length ≤ bs.length

def Positive (c : Codec α) : Prop := ∀ x, 0 < (c.encode x).length

theorem bit_size (b : Bool) (n : Nat) : (Nat.bit b n).size ≤ n.size+1 := by
  by_cases h : Nat.bit b n = 0
  · simp [h]
  · rw [Nat.size_bit h]

theorem natural_span : Span natural := by
  intro bs
  induction bs using DLDS.Encoding.BitCost.readNat.induct with
  | case1 tail =>
    intro n rest h
    simp only [natural,readNat,Option.some.injEq,Prod.mk.injEq] at h
    obtain ⟨rfl,rfl⟩ := h
    simp [natural_length,Nat.add_comm]
  | case2 b tail ih =>
    intro n rest h
    change (readNat tail).map _ = some (n,rest) at h
    cases e : readNat tail with
    | none => simp [e] at h
    | some p =>
      rcases p with ⟨v,remaining⟩
      simp only [e,Option.map_some,Option.some.injEq,Prod.mk.injEq] at h
      obtain ⟨rfl,rfl⟩ := h
      have hi := ih v remaining e
      rw [natural_length] at hi ⊢
      have hb := bit_size b v
      simp only [List.length_cons]
      omega
  | case3 bs h₁ h₂ =>
    intro n rest h
    cases bs with
    | nil => simp [natural,readNat] at h
    | cons b bs =>
      cases b with
      | false => exact False.elim (h₁ bs rfl)
      | true =>
        cases bs with
        | nil => simp [natural,readNat] at h
        | cons c cs => exact False.elim (h₂ c cs rfl)

theorem boolean_span : Span boolean := by
  intro bs x rest h
  cases bs <;> simp_all [boolean,Nat.add_comm]

theorem unit_span : Span unit := by
  intro bs x rest h
  cases x
  simp_all [unit]

theorem pair_span (a : Codec α) (b : Codec β) (ha : Span a) (hb : Span b) :
    Span (pair a b) := by
  intro bs p rest h
  cases e : a.parse bs with
  | none => simp [pair,e] at h
  | some q =>
    rcases q with ⟨x,mid⟩
    cases f : b.parse mid with
    | none => simp [pair,e,f] at h
    | some q =>
      rcases q with ⟨y,tail⟩
      simp [pair,e,f] at h
      obtain ⟨rfl,rfl⟩ := h
      have hx := ha bs x mid e
      have hy := hb mid y tail f
      simpa only [pair,List.length_append] using (by omega :
        (a.encode x).length+(b.encode y).length+tail.length ≤ bs.length)

theorem map_span (c : Codec α) (pack : β → α) (unpack : α → Option β)
    (inverse : ∀ x, unpack (pack x) = some x)
    (back : ∀ x y, unpack x = some y → pack y = x) (hc : Span c) :
    Span (mapCodec c pack unpack inverse) := by
  intro bs y rest h
  cases e : c.parse bs with
  | none => simp [mapCodec,e] at h
  | some q =>
    rcases q with ⟨x,mid⟩
    cases f : unpack x with
    | none => simp [mapCodec,e,f] at h
    | some z =>
      simp [mapCodec,e,f] at h
      obtain ⟨rfl,rfl⟩ := h
      simpa only [mapCodec,back x z f] using hc bs x mid e

theorem sum_span (a : Codec α) (b : Codec β) (ha : Span a) (hb : Span b) :
    Span (sum a b) := by
  intro bs x rest h
  cases bs with
  | nil => simp [sum] at h
  | cons tag bs =>
    cases tag with
    | false =>
      cases e : a.parse bs with
      | none => simp [sum,e] at h
      | some q =>
        rcases q with ⟨v,tail⟩
        simp only [sum,e,Option.map_some,Option.some.injEq,Prod.mk.injEq] at h
        obtain ⟨rfl,rfl⟩ := h
        have := ha bs v tail e
        change (a.encode v).length+1+tail.length <= bs.length+1
        omega
    | true =>
      cases e : b.parse bs with
      | none => simp [sum,e] at h
      | some q =>
        rcases q with ⟨v,tail⟩
        simp only [sum,e,Option.map_some,Option.some.injEq,Prod.mk.injEq] at h
        obtain ⟨rfl,rfl⟩ := h
        have := hb bs v tail e
        change (b.encode v).length+1+tail.length <= bs.length+1
        omega

theorem readN_span (c : Codec α) (hc : Span c) (n : Nat) (bs : Bits)
    (xs : List α) (rest : Bits) (h : readN c n bs = some (xs,rest)) :
    xs.length = n ∧ (xs.flatMap c.encode).length+rest.length ≤ bs.length := by
  induction n generalizing bs xs rest with
  | zero => simp only [readN,Option.some.injEq,Prod.mk.injEq] at h; obtain ⟨rfl,rfl⟩ := h; simp
  | succ n ih =>
    cases e : c.parse bs with
    | none => simp [readN,e] at h
    | some q =>
      rcases q with ⟨x,mid⟩
      cases f : readN c n mid with
      | none => simp [readN,e,f] at h
      | some q =>
        rcases q with ⟨ys,tail⟩
        simp [readN,e,f] at h
        obtain ⟨rfl,rfl⟩ := h
        obtain ⟨hlen,hspan⟩ := ih mid ys tail f
        have hx := hc bs x mid e
        simp only [List.length_cons,List.flatMap_cons,List.length_append]
        exact ⟨by omega,by omega⟩

theorem list_span (c : Codec α) (hc : Span c) : Span (list c) := by
  intro bs xs rest h
  cases e : natural.parse bs with
  | none => simp [list,e] at h
  | some q =>
    rcases q with ⟨n,mid⟩
    change (natural.parse bs).bind _ = _ at h
    simp only [e,Option.bind_some] at h
    obtain ⟨hlen,hspan⟩ := readN_span c hc n mid xs rest h
    have hn := natural_span bs n mid e
    simpa only [list,List.length_append,hlen] using (by omega :
      (natural.encode n).length+(xs.flatMap c.encode).length+rest.length ≤ bs.length)

theorem positive_progress (c : Codec α) (hc : Span c) (hp : Positive c)
    (bs : Bits) (x : α) (rest : Bits) (h : c.parse bs = some (x,rest)) :
    rest.length < bs.length := by
  have := hc bs x rest h
  have := hp x
  omega

end DLDS.Encoding.BitCost.Decode
