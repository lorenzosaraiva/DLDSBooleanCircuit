import DLDS.Flow.Certificate.RouteModel
import DLDS.Flow.MixedDomain.DAG

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.Certificate
namespace DLDS.Flow.Certificate

/-- Validity for a step: the graph is well formed, every deduction edge goes down exactly one level, and the roots are closed. -/
def _root_.DLDS.Flow.Kernel.Valid (k : _root_.DLDS.Flow.Kernel) (d : Graph) : Prop :=
  _root_.DLDS.Flow.WellFormed d ∧ _root_.DLDS.Flow.UnitLevels d ∧ _root_.DLDS.Flow.Kernel.rootsClosedB k d = true

/-- The graph is well formed, every deduction edge goes down one level, and every stored row equals the expected row. -/
def LocalChecks (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate) : Prop :=
  (_root_.DLDS.Flow.WellFormed d ∧ _root_.DLDS.Flow.UnitLevels d) ∧
    ∀ v ∈ d.NODES, _root_.DLDS.Flow.Certificate.row c v = _root_.DLDS.Flow.Certificate.expectedRow k c v

/-- The certificate passes: it is formed for the graph, it satisfies the local checks, and its roots are closed. -/
def _root_.DLDS.Flow.Certificate.Accepted (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate) : Prop :=
  _root_.DLDS.Flow.Certificate.Formed d c ∧ LocalChecks k d c ∧ _root_.DLDS.Flow.Certificate.RootsClosed d c

/-- The Boolean check of a certificate against a graph. -/
def check (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate) : Bool :=
  _root_.DLDS.Flow.Certificate.formedB d c && _root_.DLDS.Flow.wellFormedB d &&
    (d.NODES.all fun v => decide (_root_.DLDS.Flow.Certificate.row c v = _root_.DLDS.Flow.Certificate.expectedRow k c v)) &&
    _root_.DLDS.Flow.Certificate.rootsClosedB d c

theorem check_iff (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate) :
    check k d c = true ↔ _root_.DLDS.Flow.Certificate.Accepted k d c := by
  simp only [check, Bool.and_eq_true, expandedCompleteProfileB_iff,
    universalRootDischargeProfileB_iff, List.all_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨⟨expanded, domain⟩, rows⟩, roots⟩
    exact ⟨expanded, ⟨⟨domain, domain_levels d domain⟩, rows⟩, roots⟩
  · rintro ⟨expanded, ⟨⟨domain, _⟩, rows⟩, roots⟩
    exact ⟨⟨⟨expanded, domain⟩, rows⟩, roots⟩

theorem stored_eq_evaluate (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (valid : _root_.DLDS.Flow.Certificate.Accepted k d c) (v : Vertex) (listed : v ∈ d.NODES) :
    _root_.DLDS.Flow.Certificate.row c v = DLDS.Flow.Kernel.evaluateAt k d (stdFuel d) v := by
  apply kernel_fixed_eq_evaluate k d valid.2.1.1.1 (_root_.DLDS.Flow.Certificate.row c)
  · intro u member
    simpa only [_root_.DLDS.Flow.Certificate.expectedRow, valid.1.1] using valid.2.1.2 u member
  · exact listed
  · have count := countAbove_le d v
    unfold stdFuel
    omega

theorem formation_valid (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (valid : _root_.DLDS.Flow.Certificate.Accepted k d c) : _root_.DLDS.Flow.Kernel.Valid k d := by
  refine ⟨valid.2.1.1.1, valid.2.1.1.2, (DLDS.Flow.Kernel.rootsB_iff k d).mpr ?_⟩
  intro root listed terminal
  rw [← stored_eq_evaluate k d c valid root listed]
  exact valid.2.2 root listed terminal

theorem generated_stored (k : _root_.DLDS.Flow.Kernel) (d : Graph) (domain : _root_.DLDS.Flow.WellFormed d)
    (v : Vertex) (listed : v ∈ d.NODES) :
    _root_.DLDS.Flow.Certificate.row (generateFor k d) v = DLDS.Flow.Kernel.evaluateAt k d (stdFuel d) v := by
  simp only [_root_.DLDS.Flow.Certificate.row, generateFor, kernel_memo_eq_spec k d domain]
  exact DLDS.Flow.Kernel.lookup_spec k d (stdFuel d) listed

theorem generated_formation (k : _root_.DLDS.Flow.Kernel) (d : Graph) (valid : _root_.DLDS.Flow.Kernel.Valid k d) :
    _root_.DLDS.Flow.Certificate.Accepted k d (generateFor k d) := by
  refine ⟨⟨rfl, ?_⟩, ⟨⟨valid.1,valid.2.1⟩, ?_⟩, ?_⟩
  · simp [generateFor, kernel_memo_eq_spec k d valid.1,
      DLDS.Flow.Kernel.specificationProductions, List.map_map, Function.comp_def]
  · intro v listed
    rw [generated_stored k d valid.1 v listed]
    change DLDS.Flow.Kernel.evaluateAt k d (stdFuel d) v = k.step d (_root_.DLDS.Flow.Certificate.row (generateFor k d)) v
    rw [k.congr d v (_root_.DLDS.Flow.Certificate.row (generateFor k d)) (DLDS.Flow.Kernel.evaluateAt k d (stdFuel d))
      (fun u member => generated_stored k d valid.1 u (predecessor_props d valid.1 member).1)]
    exact (kernel_standard_fixed k d valid.1 v listed).symm
  · intro root listed terminal
    rw [generated_stored k d valid.1 root listed]
    exact (DLDS.Flow.Kernel.rootsB_iff k d).mp valid.2.2 root listed terminal

theorem valid_iff_exists_checked (k : _root_.DLDS.Flow.Kernel) (d : Graph) :
    _root_.DLDS.Flow.Kernel.Valid k d ↔ ∃ c, check k d c = true := by
  constructor
  · intro h
    exact ⟨generateFor k d, (check_iff k d _).mpr (generated_formation k d h)⟩
  · rintro ⟨c, h⟩
    exact formation_valid k d c ((check_iff k d c).mp h)

end DLDS.Flow.Certificate
