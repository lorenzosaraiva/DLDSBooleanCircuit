import DLDS.Flow.Validity.ProductionValidity.Main


namespace DLDS.Search.LocalTests

open DLDS.Flow.Certificate DLDS.Flow.Positions
open DLDS.Flow.Certificate (Accepted)
open DLDS.Flow (Kernel)
open DLDS.Flow.ProductionRows (kernel)
open DLDS.Flow.Routes DLDS.Flow.ProductionFlow

variable {X Y Z : Type*}

/-- Checks the three predicates on their respective coordinates of a triple. -/
def combinedTest (C : X → Bool) (L : Y → Bool) (F : Z → Bool) (p : X × Y × Z) : Bool :=
  C p.1 && L p.2.1 && F p.2.2

/-- Fixing a failing local coordinate gives a failing triple for every choice of the other coordinates. -/
theorem zeros_of_local_failure [Fintype X] [Fintype Y] [Fintype Z]
    (C : X → Bool) (L : Y → Bool) (F : Z → Bool) (y0 : Y) (h : L y0 = false) :
    Fintype.card (X × Y × Z) ≤
      Fintype.card Y * Fintype.card {p // combinedTest C L F p = false} := by
  let pack (p : X × Y × Z) : Y × {q // combinedTest C L F q = false} :=
    (p.2.1, ⟨(p.1, y0, p.2.2), by simp [combinedTest, h]⟩)
  let unpack (q : Y × {p // combinedTest C L F p = false}) : X × Y × Z :=
    (q.2.val.1, q.1, q.2.val.2.2)
  have inverse : Function.LeftInverse unpack pack := fun _ => rfl
  simpa only [Fintype.card_prod] using Fintype.card_le_of_injective pack inverse.injective

/-- Fixing a failing root coordinate gives a failing triple for every choice of the other coordinates. -/
theorem zeros_of_root_failure [Fintype X] [Fintype Y] [Fintype Z]
    (C : X → Bool) (L : Y → Bool) (F : Z → Bool) (z0 : Z) (h : F z0 = false) :
    Fintype.card (X × Y × Z) ≤
      Fintype.card Z * Fintype.card {p // combinedTest C L F p = false} := by
  let pack (p : X × Y × Z) : Z × {q // combinedTest C L F q = false} :=
    (p.2.2, ⟨(p.1, p.2.1, z0), by simp [combinedTest, h]⟩)
  let unpack (q : Z × {p // combinedTest C L F p = false}) : X × Y × Z :=
    (q.2.val.1, q.2.val.2.1, q.1)
  have inverse : Function.LeftInverse unpack pack := fun _ => rfl
  simpa only [Fintype.card_prod] using Fintype.card_le_of_injective pack inverse.injective

/-- Lists the three metadata checks followed by the production-row check for each listed vertex. -/
def localPositions (d : Graph) : List _root_.DLDS.Search.AuthorizedPositions.Position :=
  [.graphIdentity, .rowKeyOrder, .structuralDomain] ++
    (d.NODES.zipIdx.map fun e => .productionRow e.2 e.1)

/-- Lists a root-discharge check for each vertex occurrence without outgoing deductions. -/
def rootPositions (d : Graph) : List _root_.DLDS.Search.AuthorizedPositions.Position :=
  (d.NODES.zipIdx.filter fun e => (Graph.neighborhood.outgoing e.1 d).isEmpty).map
    fun e => .rootDischarge e.2 e.1

/-- The local positions followed by the root positions give the complete position list in order. -/
theorem positions_eq (d : Graph) : positions d = localPositions d ++ rootPositions d := rfl

/-- Runs the certificate check at the indexed local position. -/
def localTest (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (y : Fin (localPositions d).length) : Bool :=
  check k d c ((localPositions d).get y)

/-- Runs the certificate check at the indexed root position. -/
def rootTest (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (z : Fin (rootPositions d).length) : Bool :=
  check k d c ((rootPositions d).get z)

/-- Strong certificate formation is equivalent to passing every local and root test. -/
theorem accepted_iff_all_tests (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate) :
    _root_.DLDS.Flow.Certificate.Accepted k d c ↔
      (∀ y, localTest k d c y = true) ∧ (∀ z, rootTest k d c z = true) := by
  rw [formation_iff_no_failed_position, positions_eq, List.forall_mem_append]
  simp only [FailedAt, Bool.not_eq_false, List.forall_mem_iff_get, localTest, rootTest]

/-- Every rejected certificate has a failing local position or a failing root position. -/
theorem rejected_local_or_root (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (h : ¬ _root_.DLDS.Flow.Certificate.Accepted k d c) :
    (∃ y, localTest k d c y = false) ∨ (∃ z, rootTest k d c z = false) := by
  obtain ⟨p, mem, fail⟩ := invalid_has_failed_position k d c h
  rw [positions_eq, List.mem_append] at mem
  rcases mem with mem | mem
  · obtain ⟨i, rfl⟩ := List.get_of_mem mem
    exact Or.inl ⟨i, fail⟩
  · obtain ⟨i, rfl⟩ := List.get_of_mem mem
    exact Or.inr ⟨i, fail⟩

/-- For a rejected certificate, the number of all triples is at most the number of positions times the number of failing triples, for any predicate on the first coordinate. -/
theorem rejected_density [Fintype X] (C : X → Bool) (k : _root_.DLDS.Flow.Kernel) (d : Graph)
    (c : _root_.DLDS.Flow.Certificate) (h : ¬ _root_.DLDS.Flow.Certificate.Accepted k d c) :
    Fintype.card (X × Fin (localPositions d).length × Fin (rootPositions d).length) ≤
      (positions d).length *
        Fintype.card {p // combinedTest C (localTest k d c) (rootTest k d c) p = false} := by
  have count := position_count d
  have parts := congrArg List.length (positions_eq d)
  rw [List.length_append] at parts
  rw [count]
  rcases rejected_local_or_root k d c h with ⟨y, hy⟩ | ⟨z, hz⟩
  · apply (zeros_of_local_failure C _ (rootTest k d c) y hy).trans
    apply Nat.mul_le_mul_right
    rw [Fintype.card_fin]
    omega
  · apply (zeros_of_root_failure C (localTest k d c) _ z hz).trans
    apply Nat.mul_le_mul_right
    rw [Fintype.card_fin]
    omega

/-- For a strong certificate the combined test returns the first coordinate's predicate at every triple. -/
theorem accepted_combined (C : X → Bool) (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (h : _root_.DLDS.Flow.Certificate.Accepted k d c) :
    ∀ p, combinedTest C (localTest k d c) (rootTest k d c) p = C p.1 := by
  obtain ⟨hl, hr⟩ := (accepted_iff_all_tests k d c).mp h
  intro p
  simp [combinedTest, hl, hr]

/-- A graph is valid relative to a table exactly when some profile passes all local and root tests. -/
theorem valid_iff_tests (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) :
    DLDS.Flow.ValidWith productionList d ↔ ∃ c,
      (∀ y, localTest (kernel productionList) d c y = true) ∧
      (∀ z, rootTest (kernel productionList) d c z = true) := by
  exact (DLDS.Flow.main_with productionList d ⟨d, []⟩).2.1.trans (exists_congr (accepted_iff_all_tests _ d))

/-- Tests membership of a formula in a dependency list. -/
def depBit (H : Formula) (Γ : Dep) : Bool := decide (H ∈ Γ)

open DLDS.Flow.Routes (mem_depRemove mem_mergeDependencies)


/-- Each introduction output comes from a crossing premise route and clears exactly the discharged formula's bit. -/
theorem intro_bits (s : Spec ι) (prior : ι → List _root_.DLDS.Flow.Routes.Route) (p : ι)
    {a u seeds} (h : s.rule p = .intro a u seeds) :
    ∀ r ∈ step s prior p, ∃ r0 ∈ prior u.port, (cross u r0).isSome ∧
      ∀ H, depBit H r.1 = (depBit H r0.1 && decide (H ≠ a)) := by
  intro r hr
  simp only [step, h, List.mem_flatMap] at hr
  obtain ⟨r0, member, produced⟩ := hr
  cases hc : cross u r0 with
  | none => simp [hc] at produced
  | some tail =>
    simp only [hc, List.mem_map] at produced
    obtain ⟨word, _, rfl⟩ := produced
    refine ⟨r0, member, by simp [hc], fun H => ?_⟩
    simp only [depBit, ← Bool.decide_and, _root_.DLDS.Flow.Routes.mem_depRemove]

/-- Each elimination output comes from two routes crossing to the same tail and has the union of their dependency bits. -/
theorem elim_bits (s : Spec ι) (prior : ι → List _root_.DLDS.Flow.Routes.Route) (p : ι)
    {major minor seeds} (h : s.rule p = .elim major minor seeds) :
    ∀ r ∈ step s prior p, ∃ rM ∈ prior major.port, ∃ rm ∈ prior minor.port,
      (∃ tail, cross major rM = some tail ∧ cross minor rm = some tail) ∧
      ∀ H, depBit H r.1 = (depBit H rm.1 || depBit H rM.1) := by
  intro r hr
  simp only [step, h, List.mem_flatMap] at hr
  obtain ⟨rM, hM, rm, hm, produced⟩ := hr
  cases hl : cross major rM <;> cases hr : cross minor rm <;>
    simp only [hl, hr] at produced
  all_goals try contradiction
  split at produced
  · rename_i same
    obtain ⟨word, _, rfl⟩ := List.mem_map.mp produced
    refine ⟨rM, hM, rm, hm, ⟨_, hl, hr.trans (congrArg some (beq_iff_eq.mp same).symm)⟩, fun H => ?_⟩
    simp only [depBit, ← Bool.decide_or, _root_.DLDS.Flow.Routes.mem_mergeDependencies]
  · contradiction

/-- The dependency membership required of a stored route by one production at its vertex. -/
def ruleBits (c : _root_.DLDS.Flow.Certificate) (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) :
    Rule Vertex → Prop
  | .hyp _ => ∀ H, depBit H r.1 = decide (H = v.FORMULA)
  | .intro a u _ => ∃ r0 ∈ _root_.DLDS.Flow.Certificate.row c u.port,
      ∀ H, depBit H r.1 = (depBit H r0.1 && decide (H ≠ a))
  | .elim major minor _ => ∃ rM ∈ _root_.DLDS.Flow.Certificate.row c major.port, ∃ rm ∈ _root_.DLDS.Flow.Certificate.row c minor.port,
      ∀ H, depBit H r.1 = (depBit H rm.1 || depBit H rM.1)

/-- Every route in a passing row has an authorized table entry at its vertex that accounts for all its dependency bits. -/
theorem passing_row_bits (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) (v : Vertex)
    (pass : _root_.DLDS.Flow.Certificate.row c v = _root_.DLDS.Flow.Certificate.expectedRow (kernel productionList) c v) :
    ∀ r ∈ _root_.DLDS.Flow.Certificate.row c v, ∃ entry ∈ productionList, (entry.1 == v) = true ∧
      DLDS.Flow.ProductionRows.authorizedB c.graph v entry.2 = true ∧
      match entry.2 with
      | .hyp _ => ∀ H, depBit H r.1 = decide (H = v.FORMULA)
      | .intro a u _ => ∃ r0 ∈ _root_.DLDS.Flow.Certificate.row c u.port,
          ∀ H, depBit H r.1 = (depBit H r0.1 && decide (H ≠ a))
      | .elim major minor _ => ∃ rM ∈ _root_.DLDS.Flow.Certificate.row c major.port, ∃ rm ∈ _root_.DLDS.Flow.Certificate.row c minor.port,
          ∀ H, depBit H r.1 = (depBit H rm.1 || depBit H rM.1) := by
  intro r member
  rw [pass] at member
  obtain witness := (DLDS.Flow.ProductionRows.mem_step_iff productionList c.graph (_root_.DLDS.Flow.Certificate.row c) v r).mp member
  cases witness with
  | hyp selected _ =>
    refine ⟨_, selected.1, by simp, selected.2, fun H => ?_⟩
    simp [depBit]
  | intro selected input _ _ =>
    refine ⟨_, selected.1, by simp, selected.2, _, input, fun H => ?_⟩
    simp only [depBit, ← Bool.decide_and, _root_.DLDS.Flow.Routes.mem_depRemove]
  | elim selected left right _ _ _ =>
    refine ⟨_, selected.1, by simp, selected.2, _, left, _, right, fun H => ?_⟩
    simp only [depBit, ← Bool.decide_or, _root_.DLDS.Flow.Routes.mem_mergeDependencies]

/-- A stored route without an authorized entry accounting for its bits makes the production-row position fail at every graph and slot. -/
theorem bit_mismatch_fails (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) (v : Vertex)
    (mismatch : ∃ r ∈ _root_.DLDS.Flow.Certificate.row c v, ¬ ∃ entry ∈ productionList, (entry.1 == v) = true ∧
      DLDS.Flow.ProductionRows.authorizedB c.graph v entry.2 = true ∧ ruleBits c v r entry.2) :
    ∀ (d : Graph) (slot : Nat), FailedAt (kernel productionList) d c (.productionRow slot v) := by
  intro d slot
  obtain ⟨r, member, absent⟩ := mismatch
  change decide (_root_.DLDS.Flow.Certificate.row c v = _root_.DLDS.Flow.Certificate.expectedRow (kernel productionList) c v) = false
  apply decide_eq_false
  intro pass
  obtain ⟨entry, listed, same, allowed, bits⟩ := passing_row_bits productionList c v pass r member
  apply absent
  refine ⟨entry, listed, same, allowed, ?_⟩
  cases h : entry.2 <;> simpa [ruleBits, h] using bits

/-- For a single elimination entry and singleton premise rows, each bit in a passing output row is the disjunction of the two premise bits. -/
theorem single_elim_three_bits (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) (v : Vertex)
    (major minor : Use Vertex) (seeds : List (Seed Vertex)) (rM rm : _root_.DLDS.Flow.Routes.Route)
    (onlyEntry : productionList.filter (fun e => e.1 == v) = [(v, .elim major minor seeds)])
    (majorRow : _root_.DLDS.Flow.Certificate.row c major.port = [rM]) (minorRow : _root_.DLDS.Flow.Certificate.row c minor.port = [rm])
    (pass : _root_.DLDS.Flow.Certificate.row c v = _root_.DLDS.Flow.Certificate.expectedRow (kernel productionList) c v) :
    ∀ r ∈ _root_.DLDS.Flow.Certificate.row c v, ∀ H, depBit H r.1 = (depBit H rm.1 || depBit H rM.1) := by
  intro r member
  obtain ⟨entry, listed, same, _, bits⟩ := passing_row_bits productionList c v pass r member
  have selected : entry ∈ productionList.filter (fun e => e.1 == v) :=
    List.mem_filter.mpr ⟨listed, same⟩
  rw [onlyEntry, List.mem_singleton] at selected
  subst entry
  obtain ⟨majorRoute, hm, minorRoute, hn, result⟩ := bits
  rw [majorRow, List.mem_singleton] at hm
  rw [minorRow, List.mem_singleton] at hn
  simpa only [hm, hn] using result

end DLDS.Search.LocalTests

namespace DLDS.NonHamiltonicity

open DLDS.NonHamiltonicity.HamiltonianContext.Positional
open DLDS.Compression.HorizontalCompressionInput (RootAt)
open DLDS.Flow (Certificate)
open DLDS.Flow.ProductionRows (kernel)
open DLDS.Flow.Positions


end DLDS.NonHamiltonicity
