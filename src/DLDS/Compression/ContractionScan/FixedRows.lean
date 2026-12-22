import DLDS.Flow.Validity.GraphValidity
 

namespace DLDS.Compression.ContractionScan
open DLDS.Flow DLDS.Flow.Routes
/-- Compute rows in descending level order. Accept the resulting table only after checking its local equations. -/
def checkedRows (k : Kernel) (g : Graph) : Rows := Id.run do
  let vertices := g.NODES.mergeSort fun a b => decide (a.LEVEL ≥ b.LEVEL)
  let accumulated := vertices.foldl (fun rows v => (v,k.step g (Kernel.lookup rows) v)::rows) []
  let stored := Kernel.lookup accumulated
  if wellFormedB g && g.NODES.all (fun v => decide (stored v = k.step g stored v)) then
    return g.NODES.map fun v => (v,stored v)
  return Kernel.computedRows k g (stdFuel g)

theorem checkedRows_eq (k : Kernel) (g : Graph) :
    checkedRows k g = Kernel.computedRows k g (stdFuel g) := by
  unfold checkedRows
  dsimp only [Id.run, Bind.bind, Pure.pure]
  split
  · rename_i h
    simp only [Bool.and_eq_true] at h
    obtain ⟨formed,fixed⟩ := h
    rw [OnGraph.KernelCertificate.sharedMemo_eq, kernel_memo_eq_spec k g formed]
    apply List.map_congr_left
    intro v listed
    congr 1
    apply kernel_fixed_eq_evaluate k g formed _
    · intro u hu
      exact of_decide_eq_true (List.all_eq_true.mp fixed u hu)
    · exact listed
    · have := countAbove_le g v
      unfold stdFuel
      omega
  · rfl

private def checkedGraph (g : Graph) : Bool :=
  wellFormedB g && Certificate.rootsClosedB g ⟨g,checkedRows (ProductionRows.kernel (productions g)) g⟩

@[csimp] private theorem compile_graph_check : @validB = @checkedGraph := by
  funext g
  rw [checkedGraph,checkedRows_eq]
  rfl

end DLDS.Compression.ContractionScan

