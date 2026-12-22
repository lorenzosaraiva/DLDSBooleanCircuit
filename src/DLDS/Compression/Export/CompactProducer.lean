import DLDS.Compression.Export.CompactTransform

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Flow.Compact

def stateOf (s : State) : State := ⟨graphOf s.graph,productionListOf s.graph s.productionList⟩
def packageOf (s : State) : DLDS.ReceiverPackage :=
  let z := stateOf s
  ⟨z.graph,z.productionList,DLDS.Compression.Output.certificate z⟩
def package (k : Nat) : DLDS.ReceiverPackage := packageOf (DLDS.Compression.Output.execute k).state


theorem generated (s : State) :
    (packageOf s).certificate = DLDS.Flow.Certificate.generateFor
      (DLDS.Flow.ProductionRows.kernel (packageOf s).productionList) (packageOf s).graph :=
  DLDS.Compression.Output.certificate_eq (stateOf s)

theorem hc_valid (k : Nat) : DLDS.Flow.ValidWith (package k).productionList (package k).graph := by
  apply valid _ _ (hc_unique k) (hc_supported k) (hc_productionList_supported k)
  exact (DLDS.Compression.Output.valid_iff_live (DLDS.Compression.Output.execute_frame k)).mpr
    (DLDS.Compression.Output.roots k).1


theorem goal (k : Nat) : DLDS.hasGoal (DLDS.Size.SharingFamily.tree k).conclusion (package k).graph = true :=
  _root_.DLDS.Flow.Compact.hasGoal _ (hc_unique k) (hc_supported k) _ (DLDS.Compression.Output.original_goal k)


theorem hc_routes (k fuel : Nat) (v : Vertex)
    (listed : v ∈ (DLDS.Compression.Output.execute k).state.graph.NODES) (r : _root_.DLDS.Flow.Routes.Route) :
    r ∈ DLDS.Flow.ProductionRows.evaluate (package k).productionList (package k).graph fuel (DLDS.Flow.PastErasure.vertex v) ↔
      r ∈ DLDS.Compression.Output.evaluate (DLDS.Compression.Output.execute k).state.productionList
        (DLDS.Compression.Output.execute k).state.graph fuel v :=
  routes _ _ (hc_unique k) (hc_supported k) (hc_productionList_supported k) fuel v listed r


end DLDS.Flow.Compact
