import DLDS.Compression.SharingFamily.DependencyCoherence
import DLDS.Search.Circuit.Permitted.Inputs
import DLDS.Size.Bits.QuotientCounts
import DLDS.Size.Graph.SharingVocabulary

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Flow.GridCertificateSoundness
open DLDS.Compression.HorizontalCompressionInput DLDS.Encoding.StoredPayload
open DLDS.Search.Circuit.Permitted
namespace DLDS.Compression.CoherentQuotient.Size

def listCost (cost : α → Nat) (xs : List α) : Nat := 1+(xs.map fun x => 1+cost x).sum
def formulaCost (f : Formula) : Nat := 1+2*formulaWeight f
def vertexCost (v : Vertex) : Nat :=
  1+widthFor v.NUMBER+widthFor v.LEVEL+formulaCost v.FORMULA+1+1+listCost widthFor v.PAST
def deductionCost (e : Deduction) : Nat :=
  1+vertexCost e.START+vertexCost e.END+widthFor e.COLOUR+listCost formulaCost e.DEPENDENCY
def ancestorCost (a : Ancestral) : Nat :=
  1+vertexCost a.START+vertexCost a.END+listCost widthFor a.COLOURS
def graphCost (d : Graph) : Nat :=
  1+listCost vertexCost d.NODES+listCost deductionCost d.EDGES+listCost ancestorCost d.PATHS
def routeCost (r : _root_.DLDS.Flow.Routes.Route) : Nat := 1+listCost formulaCost r.1+listCost widthFor r.2
def rowCost (r : Vertex × List _root_.DLDS.Flow.Routes.Route) : Nat := 1+vertexCost r.1+listCost routeCost r.2
def certificateCost (c : _root_.DLDS.Flow.Certificate) : Nat := 1+graphCost c.graph+listCost rowCost c.rows

def V (b F : Nat) := 5+2*b+2*F
def D (Q F : Nat) := 1+Q*(2+2*F)
def E (Q F b : Nat) := 2+2*V b F+D Q F
def R (Q F : Nat) := 2+D Q F


theorem list_bound (xs : List α) (cost : α → Nat) (B : Nat) (each : ∀ x∈xs, cost x≤B) :
    listCost cost xs≤1+xs.length*(1+B) := by
  induction xs with
  | nil => simp [listCost]
  | cons a xs ih =>
    have head := each a (List.mem_cons_self)
    have tail := ih (fun x hx => each x (List.mem_cons_of_mem _ hx))
    simp only [listCost,List.map_cons,List.sum_cons,List.length_cons] at *
    nlinarith
theorem width_bound (n : Nat) : widthFor n≤n+1 := Nat.add_le_add_right (Nat.log_le_self 2 n) 1
theorem formula_bound (t : DLDS.NaturalDeduction.Tree) (F : Nat) (bound : ∀ f∈vocabulary t, formulaWeight f≤F)
    (f : Formula) (hf : f∈vocabulary t) : formulaCost f≤1+2*F := by
  dsimp [formulaCost]; exact Nat.add_le_add_left (Nat.mul_le_mul_left 2 (bound f hf)) 1
theorem dependency_bound (t : DLDS.NaturalDeduction.Tree) (F : Nat) (bound : ∀ f∈vocabulary t, formulaWeight f≤F)
    (xs : Dep) (nodup : xs.Nodup) (support : ∀ f∈xs, f∈vocabulary t) :
    listCost formulaCost xs≤D (vocabulary t).card F := by
  have length : xs.length≤(vocabulary t).card := by
    rw [← List.toFinset_card_of_nodup nodup]
    exact Finset.card_le_card (fun f hf => support f (List.mem_toFinset.mp hf))
  exact (list_bound xs formulaCost (1+2*F) (fun f hf => formula_bound t F bound f (support f hf))).trans
    (by dsimp [D]; rw [show 1+(1+2*F)=2+2*F by omega]; exact Nat.add_le_add_left (Nat.mul_le_mul_right _ length) 1)


end DLDS.Compression.CoherentQuotient.Size

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Flow.GridCertificateSoundness
open DLDS.Compression.HorizontalCompressionInput DLDS.Compression.SharingDependencyCoherence DLDS.Encoding.StoredPayload
open DLDS.Search.Circuit.Permitted
namespace DLDS.Compression.CoherentQuotient

def familyF (k : Nat) := (k+1)*(3*k+10)+k+2


theorem family_formula_bound (k : Nat) :
    ∀ f∈vocabulary (DLDS.Size.SharingFamily.tree k), formulaWeight f≤familyF k := by
  intro f hf
  obtain ⟨v,hv,rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp hf)
  exact DLDS.Size.SharingFamily.catalogue_weight k _
    (DLDS.Size.SharingFamily.prefix_catalogue _ _ _ (DLDS.Size.SharingFamily.body_catalogue k) 0 1 v hv)


end DLDS.Compression.CoherentQuotient

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Flow.GridCertificateSoundness
open DLDS.Compression.HorizontalCompressionInput DLDS.Compression.SharingDependencyCoherence
namespace DLDS.Compression.CoherentQuotient

def PlainRules {P : Type} : Rule P → Prop
  | .hyp ss => ss=[.plain]
  | .intro _ _ ss => ss=[]
  | .elim _ _ ss => ss=[]

theorem plain_map {P Q : Type} (f : P → Q) (p : Rule P) (h : PlainRules p) : PlainRules (p.map f) := by
  cases p <;> simp_all [PlainRules,Rule.map,Seed.map]
theorem tree_plain (t : DLDS.NaturalDeduction.Tree) (p : Ports t) : PlainRules ((treeSpec t).rule p) := by
  induction t with
  | hyp a => rfl
  | intro a b t ih =>
    cases p with
    | none => rfl
    | some p => exact plain_map _ _ (ih p)
  | elim a b t u iht ihu =>
    cases p with
    | none => rfl
    | some p => cases p with
      | inl p => exact plain_map _ _ (iht p)
      | inr p => exact plain_map _ _ (ihu p)


end DLDS.Compression.CoherentQuotient

end
