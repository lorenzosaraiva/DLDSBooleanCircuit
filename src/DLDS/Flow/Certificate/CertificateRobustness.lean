import Mathlib.Data.Fintype.Card

 



section
namespace DLDS.Search.FailureCylinders

abbrev Assignment (Coordinate Alphabet : Type) := Coordinate → Alphabet

/-- The second assignment equals the first on every coordinate of the support. -/
def AgreeOn {Coordinate Alphabet : Type} [DecidableEq Coordinate]
    (support : Finset Coordinate)
    (anchor other : Assignment Coordinate Alphabet) : Prop :=
  ∀ coordinate ∈ support, other coordinate = anchor coordinate










end DLDS.Search.FailureCylinders
end

