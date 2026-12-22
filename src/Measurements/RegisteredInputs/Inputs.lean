import DLDS.Instances.Registered.Premises
import DLDS.NonHamiltonicity.CoveringProof.Equivalence

 

namespace Measurements.RegisteredInputs
open DLDS.NonHamiltonicity.HamiltonianContext.Positional

inductive Formulation where
  | positional | covering

def registered : List (String × SourceGraphData × DLDS.NaturalDeduction.Tree) := [
  ("E3",DLDS.Instances.E3.sourceData,DLDS.Instances.E3.tree),
  ("K2+K1",DLDS.Instances.K2_K1.sourceData,DLDS.Instances.K2_K1.tree),
  ("P3",DLDS.Instances.P3.sourceData,DLDS.Instances.P3.tree),
  ("E4",DLDS.Instances.E4.sourceData,DLDS.Instances.E4.tree),
  ("K2+2K1",DLDS.Instances.K2_2K1.sourceData,DLDS.Instances.K2_2K1.tree),
  ("2K2",DLDS.Instances.TwoK2.sourceData,DLDS.Instances.TwoK2.tree),
  ("P3+K1",DLDS.Instances.P3_K1.sourceData,DLDS.Instances.P3_K1.tree),
  ("P4",DLDS.Instances.P4.sourceData,DLDS.Instances.P4.tree),
  ("K1,3",DLDS.Instances.Star.sourceData,DLDS.Instances.Star.tree),
  ("K3+K1",DLDS.Instances.K3_K1.sourceData,DLDS.Instances.K3_K1.tree),
  ("paw",DLDS.Instances.Paw.sourceData,DLDS.Instances.Paw.tree)]
def edgeB (d : SourceGraphData) (u v : Nat) := decide (sourceEdge d u v)

def witnessTree (f : Formulation) (d : SourceGraphData) : DLDS.NaturalDeduction.Tree :=
  let adj := edgeB d
  match f with
  | .positional => DLDS.NonHamiltonicity.schemaTree adj d.n
  | .covering => DLDS.NonHamiltonicity.Covering.naiveTree adj d.n

end Measurements.RegisteredInputs
