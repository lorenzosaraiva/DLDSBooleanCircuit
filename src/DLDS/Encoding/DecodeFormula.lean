import DLDS.Encoding.DecodeLists
import DLDS.Encoding.Formula

 

namespace DLDS.Encoding.BitCost.Decode

/-- Measures natural-number decoding plus character conversion, using the conversion allowance 256 + 8 times one more than the size parameter. -/
def characterMeter : Meter character := by
  unfold character
  refine mapMeter naturalMeter _ _ _ ?_ (fun n => 256+8*(n.size+1))
    (fun N => 256+8*(N+1)) ?_
  · intro n ch h
    split at h <;> simp_all
  · intro N n h
    rw [natural_length] at h
    change 256+8*(n.size+1) ≤ 256+8*(N+1)
    omega

theorem character_positive : Positive character :=
  map_positive _ _ _ _ natural_positive

theorem encoded_elements (c : Codec α) (hp : Positive c) (xs : List α) :
    xs.length ≤ (xs.flatMap c.encode).length := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have := hp x
    simp only [List.flatMap_cons,List.length_append,List.length_cons]
    omega

theorem utf8_length (ch : Char) : (String.utf8EncodeChar ch).length ≤ 4 := by
  fun_cases String.utf8EncodeChar <;> simp

/-- Unicode conversion follows ofList's flatMap of bounded-width UTF-8 chunks and its byte-array copy. The fixed per-character allowance prices the 32-bit tests/shifts; both byte-list construction and the array copy are charged. -/
def stringCharge (cs : List Char) : Nat :=
  8 + (cs.map (fun ch => 1024+32*(String.utf8EncodeChar ch).length)).sum +
    32*(cs.flatMap String.utf8EncodeChar).length

theorem stringCharge_bound (cs : List Char) : stringCharge cs ≤ 8+1280*cs.length := by
  induction cs with
  | nil => simp [stringCharge]
  | cons c cs ih =>
    have := utf8_length c
    simp only [stringCharge,List.map_cons,List.sum_cons,List.flatMap_cons,
      List.length_append,List.length_cons] at ih ⊢
    omega

/-- Decodes a list of characters and reconstructs the string, with the character conversion charged by the string cost function. -/
def stringMeter : Meter string := by
  unfold string
  refine mapMeter (listMeter characterMeter character_positive) _ _ _ ?_
    stringCharge (fun N => 8+1280*N) ?_
  · intro cs s h
    cases h
    exact String.toList_ofList
  · intro N cs h
    have hc := encoded_elements character character_positive cs
    change (natural.encode cs.length ++ cs.flatMap character.encode).length ≤ N at h
    rw [List.length_append] at h
    have := stringCharge_bound cs
    change stringCharge cs ≤ 8+1280*N
    omega

theorem readFormula_span (fuel : Nat) (bs : Bits) (f : Formula) (rest : Bits)
    (h : readFormula fuel bs = some (f,rest)) :
    (encodeFormula f).length+rest.length ≤ bs.length := by
  induction fuel generalizing bs f rest with
  | zero => simp [readFormula] at h
  | succ fuel ih =>
    cases bs with
    | nil => simp [readFormula] at h
    | cons tag bs =>
      cases tag with
      | false =>
        cases e : string.parse bs with
        | none => simp [readFormula,e] at h
        | some p =>
          rcases p with ⟨s,tail⟩
          simp [readFormula,e] at h
          obtain ⟨rfl,rfl⟩ := h
          have := stringMeter.span bs s tail e
          simp only [encodeFormula,List.length_cons]
          omega
      | true =>
        cases e : readFormula fuel bs with
        | none => simp [readFormula,e] at h
        | some p =>
          rcases p with ⟨a,mid⟩
          cases g : readFormula fuel mid with
          | none => simp [readFormula,e,g] at h
          | some p =>
            rcases p with ⟨b,tail⟩
            simp [readFormula,e,g] at h
            obtain ⟨rfl,rfl⟩ := h
            have ha := ih bs a mid e
            have hb := ih mid b tail g
            simp only [encodeFormula,List.length_cons,List.length_append]
            omega

theorem formula_span : Span formula := fun bs f rest h => readFormula_span _ bs f rest h
theorem formula_positive : Positive formula := by
  intro f; cases f <;> simp [formula,encodeFormula]

def formulaRun : Nat → Bits → Option (Formula × Bits) × Nat
  | 0,_ => (none,8)
  | fuel+1,[] => (none,counterCharge (fuel+1))
  | fuel+1,false::bs =>
    let p := stringMeter.run bs
    (p.1.map (fun (s,rest) => (.atom s,rest)),p.2+counterCharge (fuel+1))
  | fuel+1,true::bs =>
    let p := formulaRun fuel bs
    match p.1 with
    | none => (none,p.2+counterCharge (fuel+1))
    | some (a,mid) =>
      let q := formulaRun fuel mid
      (q.1.map (fun (b,rest) => (.implication a b,rest)),
        p.2+q.2+counterCharge (fuel+1))

theorem formulaRun_result (fuel : Nat) (bs : Bits) :
    (formulaRun fuel bs).1 = readFormula fuel bs := by
  induction fuel generalizing bs with
  | zero => rfl
  | succ fuel ih =>
    cases bs with
    | nil => rfl
    | cons tag bs =>
      cases tag with
      | false => simp only [formulaRun,readFormula,stringMeter.result]
      | true =>
        simp only [formulaRun,readFormula,← ih bs]
        cases (formulaRun fuel bs).1 with
        | none => rfl
        | some p =>
          rcases p with ⟨a,mid⟩
          change (formulaRun fuel mid).1.map (fun (b,rest) => (Formula.implication a b,rest)) =
            (readFormula fuel mid).bind (fun (b,rest) => some (Formula.implication a b,rest))
          rw [← ih mid]
          cases (formulaRun fuel mid).1 <;> rfl

def allowance (bs : Bits) : Option (α × Bits) → Nat
  | none => bs.length+1
  | some (_,rest) => bs.length-rest.length

def formulaUnit (N : Nat) : Nat := stringMeter.budget N+8+2*(N+1)

theorem size_self (n : Nat) : n.size ≤ n := Nat.size_le.mpr Nat.lt_two_pow_self

theorem formulaRun_bound (N fuel : Nat) (bs : Bits)
    (hf : fuel ≤ N) (hb : bs.length ≤ N) :
    (formulaRun fuel bs).2 ≤ allowance bs (formulaRun fuel bs).1 * formulaUnit N := by
  induction fuel generalizing bs with
  | zero => simp [formulaRun,allowance,formulaUnit]; nlinarith
  | succ fuel ih =>
    have cc : counterCharge (fuel+1) ≤ 8+2*(N+1) := by
      have := size_self (fuel+1)
      unfold counterCharge
      omega
    have unit_ge : 8+2*(N+1) ≤ formulaUnit N := by unfold formulaUnit; omega
    cases bs with
    | nil => simp only [formulaRun,allowance,List.length_nil]; nlinarith
    | cons tag bs =>
      have small : bs.length ≤ N := by simpa using Nat.le_of_succ_le hb
      have less : fuel ≤ N := by omega
      cases tag with
      | false =>
        have cost := stringMeter.bound N bs small
        cases e : (stringMeter.run bs).1 with
        | none => simp only [formulaRun,e,Option.map_none,allowance,List.length_cons]; unfold formulaUnit at *; nlinarith
        | some p =>
          rcases p with ⟨s,tail⟩
          have span := stringMeter.span bs s tail (by simpa only [stringMeter.result] using e)
          have consumed : 1 ≤ bs.length+1-tail.length := by omega
          simp only [formulaRun,e,Option.map_some,allowance,List.length_cons]
          unfold formulaUnit at *
          nlinarith
      | true =>
        have first := ih bs less small
        cases e : (formulaRun fuel bs).1 with
        | none =>
          simp only [e,allowance] at first
          simp only [formulaRun,e,allowance,List.length_cons]
          nlinarith
        | some p =>
          rcases p with ⟨a,mid⟩
          have spa := readFormula_span fuel bs a mid (by simpa only [formulaRun_result] using e)
          have second := ih mid less (by omega)
          simp only [e,allowance] at first
          cases g : (formulaRun fuel mid).1 with
          | none =>
            simp only [g,allowance] at second
            simp only [formulaRun,e,g,Option.map_none,allowance,List.length_cons]
            have eq : bs.length-mid.length+mid.length = bs.length := by omega
            nlinarith
          | some p =>
            rcases p with ⟨b,tail⟩
            have spb := readFormula_span fuel mid b tail (by simpa only [formulaRun_result] using g)
            simp only [g,allowance] at second
            simp only [formulaRun,e,g,Option.map_some,allowance,List.length_cons]
            have eq : (bs.length-mid.length)+(mid.length-tail.length)+1 = bs.length+1-tail.length := by omega
            nlinarith

/-- Length traversal includes binary increments and construction of its result. -/
def lengthRun : Bits → Nat × Nat
  | [] => (0,8)
  | _::bs => let p := lengthRun bs; (p.1+1,p.2+8+2*(p.1.size+1))

theorem lengthRun_result (bs : Bits) : (lengthRun bs).1 = bs.length := by
  induction bs <;> simp [lengthRun, *]

theorem lengthRun_bound (bs : Bits) : (lengthRun bs).2 ≤ 16*(bs.length+1)^2 := by
  induction bs with
  | nil => decide
  | cons b bs ih =>
    have := size_self bs.length
    simp only [lengthRun,lengthRun_result,List.length_cons]
    nlinarith

/-- Measures the input length and then parses the formula using that length as fuel. Its cost is the sum of the two measured costs plus eight. -/
def formulaMeter : Meter formula where
  run bs := let n := lengthRun bs; let p := formulaRun n.1 bs; (p.1,n.2+p.2+8)
  result bs := by simp only [lengthRun_result,formulaRun_result]; rfl
  span := formula_span
  budget N := 16*(N+1)^2+(N+1)*formulaUnit N+8
  bound N bs h := by
    have hl := lengthRun_bound bs
    have hc := formulaRun_bound N bs.length bs h h
    have ha : allowance bs (formulaRun bs.length bs).1 ≤ N+1 := by
      cases (formulaRun bs.length bs).1 <;> simp only [allowance] <;> omega
    simp only [lengthRun_result]
    nlinarith

end DLDS.Encoding.BitCost.Decode
