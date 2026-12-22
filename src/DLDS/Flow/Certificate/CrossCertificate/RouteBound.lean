import DLDS.Flow.Certificate.CrossCertificate.FilterBounds


open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.Certificate
namespace DLDS.Size.CrossCertificate

theorem full_round_subset_evaluate (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (d : Graph) (n : Nat) (v : Vertex) :
    DLDS.Flow.Kernel.lookup (_root_.DLDS.Flow.Kernel.computedRows
      (DLDS.Compression.Output.kernel productionList) d n) v ⊆
        DLDS.Compression.Output.evaluate productionList d n v := by
  induction n generalizing v with
  | zero =>
    simp only [_root_.DLDS.Flow.Kernel.computedRows,DLDS.Size.Witness.lookup_map_rows]
    split <;> simp
  | succ n ih =>
    rw [_root_.DLDS.Flow.Kernel.computedRows,DLDS.Size.Witness.lookup_map_rows]
    split
    · exact _root_.DLDS.Compression.Output.prior_mono productionList d _ _ ih v
    · exact List.nil_subset _


end DLDS.Size.CrossCertificate
