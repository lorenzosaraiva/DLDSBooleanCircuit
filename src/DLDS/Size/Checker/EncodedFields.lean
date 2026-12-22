import DLDS.Flow.Certificate.Package.PaletteBound
import DLDS.Flow.Certificate.Package.ProofDimensions

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Encoding.BitCost DLDS.Size.CrossCertificate
namespace DLDS.Size.CompactProof


def largestFormula (d : Graph) := d.NODES.toFinset.sup (fun v => DLDS.Encoding.BitCost.Cost.formula v.FORMULA)
def identifierBits (V : Nat) := 2*V+5
def vertexBits (V F : Nat) := 4*V+F+8
def dependencyBits (V F : Nat) := 1+V*(2+F)
def residualBits (V W : Nat) := 1+W*(2+identifierBits V)
def graphBits (V E A W F : Nat) :=
  let b := vertexBits V F
  3+V*(2+b)+E*(2+2*b+identifierBits V+dependencyBits V F)+A*(2+2*b+residualBits V W)
def packageBits (V E A W F R : Nat) :=
  let g := graphBits V E A W F
  let entries := V*(1+E+E^2)*(A+2)
  2*g+(1+entries*(8+4*g))+(1+V*(2+vertexBits V F+1+R*(2+(dependencyBits V F+residualBits V W))))

theorem listed_formula_bits (d : Graph) (f : Formula) (hf : f ∈ d.NODES.map Vertex.FORMULA) :
    DLDS.Encoding.BitCost.Cost.formula f ≤ largestFormula d := by
  obtain ⟨v,hv,rfl⟩ := List.mem_map.mp hf
  exact Finset.le_sup (f:=fun x : Vertex => DLDS.Encoding.BitCost.Cost.formula x.FORMULA) (List.mem_toFinset.mpr hv)


theorem dependency_field_bits (d : Graph) (xs : List Formula) (nd : xs.Nodup)
    (incl : xs ⊆ d.NODES.map Vertex.FORMULA) :
    DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula xs ≤ dependencyBits d.NODES.length (largestFormula d) := by
  have size : xs.length ≤ d.NODES.length := by
    rw [←List.toFinset_card_of_nodup nd]
    simpa using (Finset.card_le_card (show xs.toFinset ⊆ (d.NODES.map Vertex.FORMULA).toFinset from
      fun _ h => List.mem_toFinset.mpr (incl (List.mem_toFinset.mp h)))).trans (List.toFinset_card_le _)
  exact (DLDS.Flow.Compact.list_bits_bound xs DLDS.Encoding.BitCost.Cost.formula _ (fun f hf => listed_formula_bits _ _ (incl hf))).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ size) 1)


theorem length_charge {xs : List Nat} {a : Nat} (ha : a ∈ xs) : a ≤ xs.sum := by
  induction xs with
  | nil => contradiction
  | cons b bs ih =>
    rcases List.mem_cons.mp ha with rfl|hm
    · simp
    · exact (ih hm).trans (Nat.le_add_left ..)


end DLDS.Size.CompactProof
