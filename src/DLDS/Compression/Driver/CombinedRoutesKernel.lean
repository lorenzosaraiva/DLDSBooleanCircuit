import DLDS.Compression.SharingFamily.Uniform.Gate
import DLDS.Flow.Routes.RouteFlow.Soundness
import DLDS.Flow.Readings.Checker.Readings.ProductionReadings

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Output

/-- Only ordinary-continuation suppression is removed. Seed eligibility is unchanged. -/
def words (_originalEmpty zeroInputs : Bool) (tail : ColourPath) (seeds : List (Seed Vertex)) :=
  continuations zeroInputs tail seeds

def production (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex) : DLDS.Flow.ProductionRows.Production → List _root_.DLDS.Flow.Routes.Route
  | .hyp seeds => seeds.map fun seed => (_root_.DLDS.Flow.normalizeDep [v.FORMULA],seed.word)
  | .intro a u seeds => (prior u.port).flatMap fun r =>
      match cross u r with
      | none => []
      | some tail => (words r.2.isEmpty (u.colour == 0) tail seeds).map
          fun word => (depRemove r.1 a,word)
  | .elim major minor seeds => (prior major.port).flatMap fun rm =>
      (prior minor.port).flatMap fun rn =>
      match cross major rm, cross minor rn with
      | some left, some right =>
          if left == right then
            (words (rm.2.isEmpty && rn.2.isEmpty) (major.colour == 0 && minor.colour == 0) left seeds).map
              fun word => (mergeDependencies rn.1 rm.1,word)
          else []
      | _, _ => []

 
theorem production_identity (prior) (v) (p : DLDS.Flow.ProductionRows.Production) :
    production prior v p = DLDS.Flow.ProductionFlow.step (DLDS.Flow.ProductionRows.spec p) prior v := by
  cases p <;> rfl

abbrev step := DLDS.Flow.ProductionRows.step
abbrev kernel := DLDS.Flow.ProductionRows.kernel
abbrev evaluate := DLDS.Flow.ProductionRows.evaluate
abbrev check (productionList : DLDS.Flow.ProductionRows.ProductionEntries) := DLDS.Flow.Certificate.check (kernel productionList)
abbrev Valid (productionList : DLDS.Flow.ProductionRows.ProductionEntries) := _root_.DLDS.Flow.Kernel.Valid (kernel productionList)


theorem seedFirst_subset (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (n : Nat) (v : Vertex) :
    DLDS.Flow.SeedFirstProduction.evaluate productionList d n v ⊆ evaluate productionList d n v :=
  DLDS.Flow.SeedFirstProduction.evaluate_subset productionList d n v

theorem prior_mono (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (a b : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (sub : ∀ x,a x ⊆ b x) (v : Vertex) : step productionList d a v ⊆ step productionList d b v :=
  DLDS.Flow.ProductionRows.step_mono productionList d a b sub v

theorem route_sound (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (n : Nat) (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route)
    (member : r∈evaluate productionList d n v) :
    ∃ t : DLDS.NaturalDeduction.Tree, t.wellFormedB=true ∧ t.conclusion=v.FORMULA ∧
      _root_.DLDS.Flow.normalizeDep t.dependencies=r.1 := DLDS.Flow.ProductionRows.evaluate_sound productionList d n v r member

theorem words_mono (z : Bool) (tail : ColourPath) (a b : List (Seed Vertex))
    (sub : a.map Seed.word ⊆ b.map Seed.word) : continuations z tail a ⊆ continuations z tail b := by
  intro w member
  simp only [continuations,List.mem_cons] at member ⊢
  rcases member with eq|member
  · exact Or.inl eq
  · right
    split at member
    · rename_i h; simp only [h,if_true]; exact sub member
    · contradiction

theorem standard (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (domain : _root_.DLDS.Flow.WellFormed d)
    (v : Vertex) (listed : v∈d.NODES) (n : Nat) (enough : stdFuel d≤n) :
    evaluate productionList d n v=evaluate productionList d (stdFuel d) v := by
  obtain ⟨j,rfl⟩ := Nat.exists_eq_add_of_le enough
  induction j with
  | zero => simp
  | succ j ih =>
    have h := DLDS.Flow.kernel_succ_stable (kernel productionList) d domain v listed (stdFuel d+j)
      (by have bound := countAbove_le d v; unfold stdFuel; omega)
    have same : evaluate productionList d (stdFuel d+(j+1)) v=evaluate productionList d (stdFuel d+j) v := by
      simpa only [Nat.add_assoc] using h
    exact same.trans (ih (by omega))

theorem route_at_standard {k s} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (x : Vertex) (listed : x∈s.graph.NODES)
    (fuel : Nat) (r : _root_.DLDS.Flow.Routes.Route) (member : r∈evaluate s.productionList s.graph fuel x) :
    r∈evaluate s.productionList s.graph (stdFuel s.graph) x := by
  have lifted := DLDS.Flow.ProductionReadings.evaluate_mono s.productionList s.graph fuel (max fuel (stdFuel s.graph))
    (Nat.le_max_left _ _) x member
  change r∈evaluate s.productionList s.graph (max fuel (stdFuel s.graph)) x at lifted
  rwa [standard s.productionList s.graph frame.domain x listed _ (Nat.le_max_right _ _)] at lifted

end DLDS.Compression.Output
