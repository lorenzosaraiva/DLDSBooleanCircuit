import DLDS.Search.Circuit.Production.Routes

 

open DLDS.Flow.Routes
namespace DLDS.Search.Circuit

set_option maxHeartbeats 16000000
set_option maxRecDepth 20000

abbrev SeedWord (d : Graph) := {word : ColourPath // word ∈ [] :: graphWords d}

def seedModes {d : Graph} (seeds : Option (List (SeedWord d))) : List (Option ColourPath) :=
  match seeds with
  | none => [none]
  | some words => words.map fun word => some word.val


def binaryEmission {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (minors majors : List Deduction) (seeds : Option (List (SeedWord d)))
    (left right : RouteSlot n (1 + (F + I))) : List (RouteSlot n (1 + (F + I))) :=
  minors.flatMap fun minor => majors.flatMap fun major => (seedModes seeds).map fun mode =>
    binaryRouteSlot basis d minor major mode left right


theorem binaryEmission_inactive {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (minors majors : List Deduction) (seeds : Option (List (SeedWord d)))
    (left right : RouteSlot n (1 + (F + I))) (state : Bits)
    (live : left.live.value state = false ∨ right.live.value state = false) :
    Encodes basis (graphWords d) state (binaryEmission basis d minors majors seeds left right) [] := by
  apply Encodes.inactive_all
  intro entry member
  simp only [binaryEmission, List.mem_flatMap, List.mem_map] at member
  obtain ⟨minor, _, major, _, mode, _, rfl⟩ := member
  rcases live with h | h <;> simp [binaryRouteSlot, packRouteSlot, Expr.value_all, h]


end DLDS.Search.Circuit
