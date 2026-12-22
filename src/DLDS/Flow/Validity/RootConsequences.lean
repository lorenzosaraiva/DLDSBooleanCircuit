import DLDS.Flow.Validity.GraphValidity
import DLDS.Flow.Validity.ProductionValidity.Main
import DLDS.Flow.Validity.ProductionValidity.Completeness

namespace DLDS.Flow
open Routes DLDS.Compression.HorizontalCompressionInput

theorem valid_derivable {g : Graph} (valid : Valid g) :
    ∀ v, RootAt g v → DLDS.NaturalDeduction.Derives [] v.FORMULA :=
  fun v root => sound_of_some_productions g ⟨_, valid⟩ v root.1 (List.isEmpty_iff.mpr root.2)

/-- All clauses of the table-relative main theorem at the graph-determined table. -/
theorem main (g : Graph) (c : Certificate) :
    type_of% (DLDS.Flow.main_with (productions g) g c) :=
  DLDS.Flow.main_with (productions g) g c

/-- Adding table entries preserves every member of a local step on a fixed prior. -/
theorem step_mono_productionList {small large : _root_.DLDS.Flow.ProductionList} (sub : small ⊆ large)
    (g : Graph) (prior : Vertex → List Route) (v : Vertex) :
    ProductionRows.step small g prior v ⊆ ProductionRows.step large g prior v := by
  intro r hr
  simp only [ProductionRows.step,List.mem_eraseDups,List.mem_flatMap] at hr ⊢
  obtain ⟨e,he,hr⟩ := hr
  exact ⟨e, sub he, hr⟩

theorem evaluate_mono_productionList {small large : _root_.DLDS.Flow.ProductionList} (sub : small ⊆ large)
    (g : Graph) (fuel : Nat) (v : Vertex) :
    _root_.DLDS.Compression.Output.evaluate small g fuel v ⊆ _root_.DLDS.Compression.Output.evaluate large g fuel v := by
  induction fuel generalizing v with
  | zero => exact List.Subset.refl _
  | succ n ih =>
    exact List.Subset.trans (step_mono_productionList sub g _ v) (ProductionRows.step_mono large g _ _ ih v)

theorem validWith_of_valid {g : Graph} {productionList : _root_.DLDS.Flow.ProductionList} (valid : Valid g)
    (sub : productionList ⊆ productions g)
    (live : ∀ v, RootAt g v → _root_.DLDS.Compression.Output.evaluate productionList g (stdFuel g) v ≠ []) : _root_.DLDS.Flow.ValidWith productionList g := by
  refine ⟨valid.1, valid.2.1, (Kernel.rootsB_iff ..).mpr ?_⟩
  intro v hv terminal
  exact ⟨live v ⟨hv, List.isEmpty_iff.mp terminal⟩, fun r hr =>
    ((Kernel.rootsB_iff ..).mp valid.2.2 v hv terminal).2 r (evaluate_mono_productionList sub g _ v hr)⟩


end DLDS.Flow

