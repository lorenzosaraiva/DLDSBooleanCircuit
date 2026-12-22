import DLDS.Search.RouteTests


namespace DLDS.Search.ReadingTests

open DLDS.Flow (Certificate)
open DLDS.Flow.Certificate (row expectedRow)
open DLDS.Flow.Positions DLDS.Flow.Routes
open DLDS.Flow.ReadingTrees DLDS.Flow.ProductionReadings
open DLDS.Flow.ProductionRows (kernel)
open DLDS.Search.LocalTests

universe u

/-- At a listed terminal vertex, every route yielded by the reading has empty dependencies and an exhausted path. -/
def Passes (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (k : ReadingTree) : Prop :=
  vertex k ∈ d.NODES → (Graph.neighborhood.outgoing (vertex k) d).isEmpty = true →
    ∀ r, Yields productionList d k r → r.1 = [] ∧ r.2 = []

/-- The classical Boolean test for closure of a single reading at a listed terminal vertex. -/
noncomputable def readingTest (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (k : ReadingTree) : Bool := by
  classical exact decide (Passes productionList d k)

/-- The Boolean reading test recognizes the closure condition. -/
theorem readingTest_iff (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (k : ReadingTree) :
    readingTest productionList d k = true ↔ Passes productionList d k := by
  classical simp [readingTest]

/-- Every reading passes on a graph valid for the given production list. -/
theorem valid_readings_pass {productionList : _root_.DLDS.Flow.ProductionList} {d : Graph} (valid : DLDS.Flow.ValidWith productionList d) :
    ∀ k, readingTest productionList d k = true := by
  have verdict := ((DLDS.Flow.main_with productionList d ⟨d, []⟩).2.2.1.mp valid).2.2
  intro k
  apply (readingTest_iff ..).mpr
  exact fun listed terminal r yields => verdict.2 _ listed terminal k r rfl yields

/-- Validity is equivalent to the domain and level conditions, a reading at every root, and closure of every reading. -/
theorem valid_iff_readings (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) :
    DLDS.Flow.ValidWith productionList d ↔ DLDS.Flow.Domain d ∧ DLDS.Flow.UnitLevels d ∧
      (∀ v ∈ d.NODES, (Graph.neighborhood.outgoing v d).isEmpty = true →
        ∃ k, occurrenceAt productionList d v k) ∧ ∀ k, readingTest productionList d k = true := by
  have views := (DLDS.Flow.main_with productionList d ⟨d, []⟩).2.2.1
  constructor
  · intro valid
    obtain ⟨domain, levels, roots, _⟩ := views.mp valid
    exact ⟨domain, levels, roots, valid_readings_pass valid⟩
  · rintro ⟨domain, levels, roots, pass⟩
    apply views.mpr
    refine ⟨domain, levels, roots, ?_⟩
    rintro _ listed terminal k r rfl yields
    exact (readingTest_iff ..).mp (pass k) listed terminal r yields

/-- One certificate for a valid graph passes the combined test for every choice of reading and both position indices. -/
theorem valid_all_pass {productionList : _root_.DLDS.Flow.ProductionList} {d : Graph} (valid : DLDS.Flow.ValidWith productionList d) :
    ∃ c, ∀ (X : Type u) (reading : X → ReadingTree)
      (p : X × Fin (localPositions d).length × Fin (rootPositions d).length),
      combinedTest (fun x => readingTest productionList d (reading x))
        (localTest (kernel productionList) d c) (rootTest (kernel productionList) d c) p = true := by
  obtain ⟨c, cert⟩ := (DLDS.Flow.main_with productionList d ⟨d, []⟩).2.1.mp valid
  refine ⟨c, fun X reading p => ?_⟩
  rw [accepted_combined _ _ _ _ cert]
  exact valid_readings_pass valid _

/-- For an invalid graph and any certificate, failing triples satisfy the position-count density bound for every finite reading coordinate. -/
theorem invalid_density {productionList : _root_.DLDS.Flow.ProductionList} {d : Graph} (invalid : ¬ DLDS.Flow.ValidWith productionList d) :
    ∀ (c : Certificate) (X : Type u) [Fintype X] (reading : X → ReadingTree),
      Fintype.card (X × Fin (localPositions d).length × Fin (rootPositions d).length) ≤
        (positions d).length * Fintype.card {p // combinedTest
          (fun x => readingTest productionList d (reading x))
          (localTest (kernel productionList) d c) (rootTest (kernel productionList) d c) p = false} := by
  intro c X _ reading
  apply rejected_density
  exact fun accepted => invalid ((DLDS.Flow.main_with productionList d c).2.1.mpr ⟨c, accepted⟩)

/-- When all local tests pass, a stored route at a listed vertex is exactly a route yielded there by some reading. -/
theorem mem_row_iff_yields {productionList : _root_.DLDS.Flow.ProductionList} {d : Graph} {c : Certificate}
    (locals : ∀ y, localTest (kernel productionList) d c y = true) {v : Vertex} (listed : v ∈ d.NODES)
    (r : Route) : r ∈ row c v ↔ ∃ k, vertex k = v ∧ Yields productionList d k r := by
  have checkLocal (p) (hp : p ∈ localPositions d) : check (kernel productionList) d c p = true := by
    obtain ⟨i, hi⟩ := List.get_of_mem hp
    simpa only [localTest, hi] using locals i
  have same : c.graph = d :=
    of_decide_eq_true (checkLocal .graphIdentity (by simp [localPositions]))
  have domain : DLDS.Flow.WellFormed d :=
    checkLocal .structuralDomain (by simp [localPositions])
  have fixed (w : Vertex) (hw : w ∈ d.NODES) :
      row c w = DLDS.Flow.ProductionRows.step productionList d (row c) w := by
    have mem : w ∈ d.NODES.zipIdx.map Prod.fst := by simpa using hw
    obtain ⟨⟨_, slot⟩, he, rfl⟩ := List.mem_map.mp mem
    have h := checkLocal (.productionRow slot _) (List.mem_append_right _
      (List.mem_map.mpr ⟨_, he, rfl⟩))
    simpa only [check, decide_eq_true_eq, expectedRow, same] using h
  constructor
  · intro hr
    have eq := DLDS.Flow.kernel_fixed_eq_evaluate (kernel productionList) d domain (row c) fixed
      (stdFuel d) v listed (by have bound := countAbove_le d v; unfold stdFuel; omega)
    exact evaluateAt_payload productionList d _ v _ (eq ▸ hr)
  · rintro ⟨k, rfl, yields⟩
    obtain ⟨fuel, mem⟩ := payload_eventually yields
    exact RouteTests.evaluate_subset_rows productionList d (row c) domain
      (fun w hw z hz => (fixed w hw).symm ▸ hz) fuel _ listed (mem fuel le_rfl)

/-- A reading fails precisely at a listed terminal vertex where it yields an open dependency or unconsumed colour. -/
theorem readingTest_false_iff (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (k : ReadingTree) :
    readingTest productionList d k = false ↔ vertex k ∈ d.NODES ∧
      (Graph.neighborhood.outgoing (vertex k) d).isEmpty = true ∧
      ∃ r, Yields productionList d k r ∧ (r.1 ≠ [] ∨ r.2 ≠ []) := by
  classical
  rw [← Bool.not_eq_true, readingTest_iff]
  simp only [Passes, Classical.not_imp, Classical.not_forall, not_and_or]


/-- With passing local tests, a listed root fails precisely when it has a failing reading or has no reading. -/
theorem root_fails_iff_readings {productionList : _root_.DLDS.Flow.ProductionList} {d : Graph} {c : Certificate}
    (locals : ∀ y, localTest (kernel productionList) d c y = true) {v : Vertex} (listed : v ∈ d.NODES)
    (terminal : (Graph.neighborhood.outgoing v d).isEmpty = true) :
    ∀ slot, FailedAt (kernel productionList) d c (.rootDischarge slot v) ↔
      (∃ k, vertex k = v ∧ readingTest productionList d k = false) ∨ ¬ ∃ k, occurrenceAt productionList d v k := by
  classical
  intro slot
  rw [DLDS.Flow.ProductionValidity.root_failure_positive_or_absence]
  apply or_congr
  · constructor
    · rintro ⟨r, mem, defect⟩
      obtain ⟨k, place, yields⟩ := (mem_row_iff_yields locals listed r).mp mem
      exact ⟨k, place, (readingTest_false_iff ..).mpr
        ⟨place ▸ listed, place ▸ terminal, r, yields, defect⟩⟩
    · rintro ⟨k, rfl, fails⟩
      obtain ⟨_, _, r, yields, defect⟩ := (readingTest_false_iff ..).mp fails
      exact ⟨r, (mem_row_iff_yields locals listed r).mpr ⟨k, rfl, yields⟩, defect⟩
  · constructor
    · rintro empty ⟨k, place, r, yields⟩
      have mem := (mem_row_iff_yields locals listed r).mpr ⟨k, place, yields⟩
      change row c v = [] at empty
      simp [empty] at mem
    · intro absent
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro r mem
      obtain ⟨k, place, yields⟩ := (mem_row_iff_yields locals listed r).mp mem
      exact absent ⟨k, place, r, yields⟩

end DLDS.Search.ReadingTests
