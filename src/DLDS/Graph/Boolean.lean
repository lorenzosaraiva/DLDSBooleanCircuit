import DLDS.Graph.RuleVectors

 

open scoped Classical

namespace DLDS.Flow.Semantic


/-- Check if a rule is active based on its activation bits. Intro and repetition rules need one input; elim rules need both inputs. -/
def is_rule_active {n : Nat} (r : Rule n) : Bool :=
  match r.activation with
  | ActivationBits.intro b      => b
  | ActivationBits.elim b1 b2   => b1 && b2
  | ActivationBits.repetition b => b

/-- XOR-based "exactly one true" checker. Returns true iff exactly one element of the list is true. This is the core conflict detection mechanism for the circuit. -/
def multiple_xor : List Bool → Bool
  | []      => false
  | [x]     => x
  | x :: xs => (x && not (List.or xs)) || (not x && multiple_xor xs)

/-- Extract activation status of all rules in a list. -/
def extract_activations {n : Nat} (rules : List (Rule n)) : List Bool :=
  rules.map is_rule_active

/-- Mask a list of bools: AND each element with a single bool. -/
def and_bool_list (b : Bool) (l : List Bool) : List Bool :=
  l.map (fun x => b && x)

/-- Bitwise OR over a list of boolean vectors. Used to combine outputs from multiple rules (only one should be non-zero). -/
def list_or {n : Nat} (vecs : List (List.Vector Bool n)) : List.Vector Bool n :=
  vecs.foldl (fun acc v => acc.zipWith (· || ·) v) (List.Vector.replicate n false)


end DLDS.Flow.Semantic
