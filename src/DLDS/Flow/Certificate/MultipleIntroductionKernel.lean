import DLDS.Flow.Certificate.RouteModel
import DLDS.Flow.Routes.Multiple.IntroductionDAG

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.Certificate
namespace DLDS.Flow.Kernel

def computedRows (k : DLDS.Flow.Kernel) (d : Graph) : Nat → _root_.DLDS.Flow.Routes.Rows
  | 0 => d.NODES.map fun v => (v, [])
  | fuel+1 =>
      let preceding := computedRows k d fuel
      d.NODES.map fun v => (v, k.step d (DLDS.Flow.Kernel.lookup preceding) v)

end DLDS.Flow.Kernel

namespace DLDS.Flow.OnGraph.KernelCertificate

theorem sharedMemo_eq (k : _root_.DLDS.Flow.Kernel) (d : Graph) : ∀ fuel,
    _root_.DLDS.Flow.Kernel.computedRows k d fuel = DLDS.Flow.Kernel.memoAt k d fuel := by
  intro fuel
  induction fuel with
  | zero => rfl
  | succ fuel ih => simp only [_root_.DLDS.Flow.Kernel.computedRows, DLDS.Flow.Kernel.memoAt, ih]

theorem shared_certificate_eq (k : _root_.DLDS.Flow.Kernel) (d : Graph) :
    (⟨d, _root_.DLDS.Flow.Kernel.computedRows k d (stdFuel d)⟩ : _root_.DLDS.Flow.Certificate) = generateFor k d := by
  simp only [generateFor, sharedMemo_eq]

def Valid (k : _root_.DLDS.Flow.Kernel) (d : Graph) : Prop :=
  DLDS.Flow.OnGraph.Domain d ∧ _root_.DLDS.Flow.UnitLevels d ∧ _root_.DLDS.Flow.Kernel.rootsClosedB k d = true

def LocalChecks (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate) : Prop :=
  (DLDS.Flow.OnGraph.Domain d ∧ _root_.DLDS.Flow.UnitLevels d) ∧
    ∀ v ∈ d.NODES, _root_.DLDS.Flow.Certificate.row c v = _root_.DLDS.Flow.Certificate.expectedRow k c v

def StrongCertificate (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate) : Prop :=
  _root_.DLDS.Flow.Certificate.Formed d c ∧ LocalChecks k d c ∧ _root_.DLDS.Flow.Certificate.RootsClosed d c

def check (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate) : Bool :=
  _root_.DLDS.Flow.Certificate.formedB d c && _root_.DLDS.Flow.OnGraph.domainB d &&
    (d.NODES.all fun v => decide (_root_.DLDS.Flow.Certificate.row c v = _root_.DLDS.Flow.Certificate.expectedRow k c v)) &&
    _root_.DLDS.Flow.Certificate.rootsClosedB d c

theorem check_iff (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate) :
    check k d c = true ↔ StrongCertificate k d c := by
  simp only [check, Bool.and_eq_true, expandedCompleteProfileB_iff,
    universalRootDischargeProfileB_iff, List.all_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨⟨expanded, domain⟩, rows⟩, roots⟩
    exact ⟨expanded, ⟨⟨domain, domain_levels d domain⟩, rows⟩, roots⟩
  · rintro ⟨expanded, ⟨⟨domain, _⟩, rows⟩, roots⟩
    exact ⟨⟨⟨expanded, domain⟩, rows⟩, roots⟩


theorem generated_stored (k : _root_.DLDS.Flow.Kernel) (d : Graph) (domain : DLDS.Flow.OnGraph.Domain d)
    (v : Vertex) (listed : v ∈ d.NODES) :
    _root_.DLDS.Flow.Certificate.row (generateFor k d) v = DLDS.Flow.Kernel.evaluateAt k d (stdFuel d) v := by
  simp only [_root_.DLDS.Flow.Certificate.row, generateFor, kernel_memo_eq_spec k d domain]
  exact DLDS.Flow.Kernel.lookup_spec k d (stdFuel d) listed

theorem generated_formation (k : _root_.DLDS.Flow.Kernel) (d : Graph) (valid : DLDS.Flow.OnGraph.KernelCertificate.Valid k d) :
    StrongCertificate k d (generateFor k d) := by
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


end DLDS.Flow.OnGraph.KernelCertificate
