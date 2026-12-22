import Mathlib.Data.Nat.Size

 

namespace DLDS.Encoding.BitCost
abbrev Bits := List Bool

structure Codec (α : Type) where
  encode : α → Bits
  parse : Bits → Option (α × Bits)
  prefix_law : ∀ x rest, parse (encode x ++ rest) = some (x,rest)

def Codec.decode (c : Codec α) (bits : Bits) : Option α := do
  let (x,rest) ← c.parse bits
  if rest.isEmpty then some x else none

theorem Codec.roundtrip (c : Codec α) (x : α) : c.decode (c.encode x) = some x := by
  have h := c.prefix_law x []
  simp only [List.append_nil] at h
  simp [DLDS.Encoding.BitCost.Codec.decode,h]


def boolean : Codec Bool where
  encode b := [b]
  parse | [] => none | b::rest => some (b,rest)
  prefix_law _ _ := rfl

def digitStream : Bits → Bits
  | [] => [false]
  | b::bs => true::b::digitStream bs

def readNat : Bits → Option (Nat × Bits)
  | false::rest => some (0,rest)
  | true::b::rest => (readNat rest).map fun (n,tail) => (Nat.bit b n,tail)
  | _ => none

theorem nat_prefix (n : Nat) (rest : Bits) :
    readNat (digitStream n.bits ++ rest) = some (n,rest) := by
  induction n using Nat.binaryRec' with
  | zero => rfl
  | bit b n h ih => simp [Nat.bits_append_bit n b h,digitStream,readNat,ih]

def natural : Codec Nat := ⟨fun n => digitStream n.bits,readNat,nat_prefix⟩

theorem digit_length (bits : Bits) : (digitStream bits).length = 2*bits.length+1 := by
  induction bits with
  | nil => rfl
  | cons b bs ih => simp [digitStream,ih]; omega

theorem natural_length (n : Nat) : (natural.encode n).length = 2*n.size+1 := by
  simpa [natural,Nat.size_eq_bits_len] using digit_length n.bits

/-- Concatenates the component encodings and decodes the second component from the bits left by the first. -/
def pair (a : Codec α) (b : Codec β) : Codec (α × β) where
  encode x := a.encode x.1 ++ b.encode x.2
  parse bits := do
    let (x,rest) ← a.parse bits
    let (y,tail) ← b.parse rest
    pure ((x,y),tail)
  prefix_law x rest := by simp [List.append_assoc,a.prefix_law,b.prefix_law]

/-- A partial inverse permits rejecting malformed scalar encodings. -/
def mapCodec (c : Codec α) (pack : β → α) (unpack : α → Option β)
    (inverse : ∀ x, unpack (pack x) = some x) : Codec β where
  encode x := c.encode (pack x)
  parse bits := do
    let (a,rest) ← c.parse bits
    let b ← unpack a
    pure (b,rest)
  prefix_law x rest := by simp [c.prefix_law,inverse]

def readN (c : Codec α) : Nat → Bits → Option (List α × Bits)
  | 0,bits => some ([],bits)
  | n+1,bits => do
    let (x,rest) ← c.parse bits
    let (xs,tail) ← readN c n rest
    pure (x::xs,tail)

theorem readN_prefix (c : Codec α) (xs : List α) (rest : Bits) :
    readN c xs.length (xs.flatMap c.encode ++ rest) = some (xs,rest) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [readN,List.append_assoc,c.prefix_law,ih]

/-- Encodes the length followed by each element and decodes exactly the indicated number of elements. -/
def list (c : Codec α) : Codec (List α) where
  encode xs := natural.encode xs.length ++ xs.flatMap c.encode
  parse bits := do
    let (n,rest) ← natural.parse bits
    readN c n rest
  prefix_law xs rest := by simp [List.append_assoc,natural.prefix_law,readN_prefix]

theorem list_length (c : Codec α) (xs : List α) :
    ((list c).encode xs).length = 2*xs.length.size+1 + (xs.map fun x => (c.encode x).length).sum := by
  simp [list,natural_length,List.length_flatMap]

/-- Encodes a character by its natural-number value and accepts a number when converting it to a character and back preserves it. -/
def character : Codec Char := mapCodec natural Char.toNat
  (fun n => if (Char.ofNat n).toNat = n then some (Char.ofNat n) else none)
  (by intro c; simp)

/-- Encodes a string as a list of characters and reconstructs it from that list. -/
def string : Codec String := mapCodec (list character) String.toList
  (fun cs => some (String.ofList cs)) (by intro s; simp)

/-- Encodes the unit value by the empty bitstring and consumes no bits when decoding it. -/
def unit : Codec Unit where
  encode _ := []
  parse bs := some ((),bs)
  prefix_law x rest := by cases x; rfl

/-- Tags a left summand with false and a right summand with true, then uses the corresponding component codec. -/
def sum (a : Codec α) (b : Codec β) : Codec (Sum α β) where
  encode | .inl x => false::a.encode x | .inr y => true::b.encode y
  parse
    | false::bs => (a.parse bs).map fun (x,rest) => (.inl x,rest)
    | true::bs => (b.parse bs).map fun (y,rest) => (.inr y,rest)
    | [] => none
  prefix_law x rest := by cases x <;> simp [a.prefix_law,b.prefix_law]

end DLDS.Encoding.BitCost
