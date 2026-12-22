import DLDS.Compression.Input.Sharing

namespace Measurements.GraphInputs
open Lean DLDS.Flow.ProductionFlow
abbrev Tree := DLDS.NaturalDeduction.Tree


/-- Closed example trees. -/
def namedTrees : List (String × Tree) := Id.run do
  let a := Formula.atom "A"
  let aa := a >> a
  let h := a >> aa
  return [
    ("E9", .intro a aa (.elim h aa (.intro h aa (.elim a aa (.hyp h) (.hyp a)))
      (.intro a aa (.intro a a (.hyp a))))),
    ("S3", DLDS.Size.SharingFamily.tree 3),
    ("C6", .intro a a (.elim aa a (.intro aa a (.hyp a)) (.intro a a (.hyp a))))]


end Measurements.GraphInputs
