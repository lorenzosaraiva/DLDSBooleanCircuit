import Mathlib.Algebra.Order.Group.Nat
import DLDS.Encoding.Bit
import DLDS.Graph.DeductionGraph

 

namespace DLDS.Encoding.BitCost

def formulaNodes : Formula → Nat
  | .atom _ => 1
  | .implication a b => 1+formulaNodes a+formulaNodes b

def encodeFormula : Formula → Bits
  | .atom name => false::string.encode name
  | .implication a b => true::(encodeFormula a ++ encodeFormula b)

/-- The bound is derived from the supplied bit length in formula.parse. Both recursive children use strictly smaller fuel; malformed inputs terminate. -/
def readFormula : Nat → Bits → Option (Formula × Bits)
  | 0,_ => none
  | _+1,false::bs => (string.parse bs).map fun (name,rest) => (.atom name,rest)
  | n+1,true::bs => do
      let (a,rest) ← readFormula n bs
      let (b,tail) ← readFormula n rest
      pure (.implication a b,tail)
  | _+1,[] => none

theorem formula_nodes_length (f : Formula) : formulaNodes f ≤ (encodeFormula f).length := by
  induction f with
  | atom s => simp [formulaNodes,encodeFormula]
  | implication a b ha hb => simp only [formulaNodes,encodeFormula,List.length_cons,List.length_append]; omega

theorem formula_prefix (f : Formula) (fuel : Nat) (enough : formulaNodes f ≤ fuel) (rest : Bits) :
    readFormula fuel (encodeFormula f ++ rest) = some (f,rest) := by
  induction f generalizing fuel rest with
  | atom s =>
    cases fuel with
    | zero => simp [formulaNodes] at enough
    | succ fuel => simp [encodeFormula,readFormula,string.prefix_law]
  | implication a b ha hb =>
    cases fuel with
    | zero => simp [formulaNodes] at enough
    | succ fuel =>
      have ea : formulaNodes a ≤ fuel := by simp only [formulaNodes] at enough; omega
      have eb : formulaNodes b ≤ fuel := by simp only [formulaNodes] at enough; omega
      simp only [encodeFormula,List.cons_append,List.append_assoc,readFormula]
      rw [ha fuel ea]
      change (readFormula fuel (encodeFormula b ++ rest)).bind
        (fun p => some (Formula.implication a p.1,p.2)) = _
      rw [hb fuel eb]
      rfl

/-- Uses the recursive formula encoding and bounds the parser fuel by the bitstring length. -/
def formula : Codec Formula where
  encode := encodeFormula
  parse bs := readFormula bs.length bs
  prefix_law f rest := formula_prefix f _
    ((formula_nodes_length f).trans (by simp)) rest

end DLDS.Encoding.BitCost
