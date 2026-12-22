import DLDS.Flow.Certificate.MultipleIntroductionKernel
import DLDS.Flow.Routes.Multiple.IntroductionSoundness

 


open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.Certificate DLDS.Flow.GridCertificateSoundness
namespace DLDS.Flow.OnGraph
set_option maxHeartbeats 3000000


def StrongCertificate (variant : Variant) (d : Graph) (c : _root_.DLDS.Flow.Certificate) : Prop :=
  DLDS.Flow.OnGraph.KernelCertificate.StrongCertificate (kernel variant) d c


def generateCertificate (variant : Variant) (d : Graph) : _root_.DLDS.Flow.Certificate :=
  generateFor (kernel variant) d


theorem generated_stored (variant : Variant) (d : Graph) (domain : DLDS.Flow.OnGraph.Domain d)
    (v : Vertex) (listed : v ∈ d.NODES) :
    _root_.DLDS.Flow.Certificate.row (generateCertificate variant d) v = evaluateAt variant d (stdFuel d) v := by
  simp only [_root_.DLDS.Flow.Certificate.row, generateCertificate, generateFor,
    kernel_memo_eq_spec (kernel variant) d domain]
  rw [DLDS.Flow.Kernel.lookup_spec (kernel variant) d (stdFuel d) listed, kernel_evaluate]

theorem generated_formation (variant : Variant) (d : Graph) (valid : DLDS.Flow.OnGraph.Valid variant d) :
    StrongCertificate variant d (generateCertificate variant d) := by
  refine ⟨⟨rfl, ?_⟩, ⟨⟨valid.1,valid.2.1⟩, ?_⟩, ?_⟩
  · simp [generateCertificate, generateFor, DLDS.Flow.Kernel.memoAt,
      kernel_memo_eq_spec (kernel variant) d valid.1, DLDS.Flow.Kernel.specificationProductions,
      List.map_map, Function.comp_def]
  · intro v listed
    rw [generated_stored variant d valid.1 v listed]
    change evaluateAt variant d (stdFuel d) v =
      (kernel variant).step d (_root_.DLDS.Flow.Certificate.row (generateCertificate variant d)) v
    rw [(kernel variant).congr d v (_root_.DLDS.Flow.Certificate.row (generateCertificate variant d))
      (DLDS.Flow.Kernel.evaluateAt (kernel variant) d (stdFuel d)) (by
        intro u member
        rw [generated_stored variant d valid.1 u (predecessor_props d valid.1 member).1,
          kernel_evaluate])]
    simpa only [kernel_evaluate] using
      (kernel_standard_fixed (kernel variant) d valid.1 v listed).symm
  · intro root listed terminal
    rw [generated_stored variant d valid.1 root listed]
    exact (rootsB_iff variant d).mp valid.2.2 root listed terminal


end DLDS.Flow.OnGraph
