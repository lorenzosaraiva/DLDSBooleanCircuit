import DLDS.Compression.Ancestry.Driver
import DLDS.Compression.SharingFamily.FamilyStructure.Preservation

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

def DerivedAddresses (s : State) : Prop := ∀ e∈s.productionList,
  match e.2 with
  | .hyp _ => True
  | .intro _ _ ss => ss=addresses s.graph e.1
  | .elim _ _ ss => ss=addresses s.graph e.1

theorem deduction_addresses (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) :
    DerivedAddresses (deduction s u v p) := by
  intro e he
  obtain ⟨⟨x,q⟩,_,rfl⟩ := List.mem_map.mp he
  cases q <;> simp [deduction,transportProduction]

theorem fan_addresses (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan) :
    DerivedAddresses (DLDS.Compression.Fan.applyPlan s u v p) := by
  intro e he
  obtain ⟨⟨x,q⟩,_,rfl⟩ := List.mem_map.mp he
  cases q <;> simp [DLDS.Compression.Fan.applyPlan,DLDS.Compression.Fan.production]

theorem recolour_addresses (s : State) (e : Deduction) : DerivedAddresses (DLDS.Compression.JointRecolour.apply s e) := by
  intro entry he
  obtain ⟨⟨x,q⟩,_,rfl⟩ := List.mem_map.mp he
  cases q <;> simp [DLDS.Compression.JointRecolour.apply,DLDS.Compression.JointRecolour.production]

theorem mde_addresses (s : State) (u v : Vertex) (moved : Graph) : DerivedAddresses (mdeState s u v moved) := by
  intro e he
  obtain ⟨⟨x,q⟩,_,rfl⟩ := List.mem_map.mp he
  cases q <;> simp [mdeState,DLDS.Compression.SharingActions.mdeProductions,Rule.map]

theorem joint_addresses (s : State) (u v : Vertex) (z : State) (chosen : joint s u v=some z) :
    DerivedAddresses z := by
  unfold joint at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption,Bind.bind,Option.bind] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact recolour_addresses _ _

theorem extended_addresses (s : State) (u v : Vertex) (z : State) (chosen : mdeExtended s u v=some z) :
    DerivedAddresses z := by
  unfold mdeExtended at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals cases chosen; exact mde_addresses _ _ _ _

theorem initial_addresses (k : Nat) : DerivedAddresses (initial k) := by
  intro e he
  have empty := DLDS.Compression.SharingFamily.Preservation.tree_seedless (DLDS.Size.SharingFamily.tree k) e he
  rcases e with ⟨x,q⟩
  cases q <;> simp_all [DLDS.Flow.SeedFirstProduction.NoDerived,initial,addresses,DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph]

end DLDS.Compression.Ancestry.Uniform

namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem next_addresses (phase : Phase) (s : State) (u v : Vertex) (name : String) (z : State)
    (chosen : next phase s u v=some (name,z)) : DerivedAddresses z := by
  cases phase with
  | mue =>
    simp only [next] at chosen
    split at chosen
    · split at chosen
      · cases chosen; exact deduction_addresses _ _ _ _
      · contradiction
    · cases hj : joint s u v with
      | none => simp [hj] at chosen
      | some out =>
        simp only [hj,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact joint_addresses _ _ _ _ hj
  | mde =>
    simp only [next,DLDS.Compression.SharingFamily.next] at chosen
    split at chosen
    · cases chosen; exact mde_addresses _ _ _ _
    · cases hj : mdeExtended s u v with
      | none => simp [hj] at chosen
      | some out =>
        simp only [hj,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact extended_addresses _ _ _ _ hj

theorem action_addresses (phase : Phase) (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action phase s u v=some a) : DerivedAddresses a.next := by
  unfold action at chosen
  cases hn : next phase s u v with
  | none => simp [hn] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [hn,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_addresses _ _ _ _ _ _ hn
    · contradiction

theorem trace_addresses {phase s z} (trace : Trace phase s z) (prior : DerivedAddresses s) :
    DerivedAddresses z := by
  induction trace with
  | refl => exact prior
  | @step s z u v rest a head chosen tail ih => exact ih (action_addresses _ _ _ _ _ chosen)


end DLDS.Compression.Ancestry.AncestrySchedule
