import DLDS.Flow.Certificate.SubsetVerification


section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
open DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

namespace DLDS.Size.CrossCertificate


def dependencySets (row : List _root_.DLDS.Flow.Routes.Route) : Finset (Finset Formula) :=
  (row.map fun r => r.1.toFinset).toFinset

/-- Sums the lengths of the route lists in the certificate rows. -/
def _root_.DLDS.Size.routeCount (certificate : _root_.DLDS.Flow.Certificate) : Nat :=
  (certificate.rows.map fun row => row.2.length).sum


end DLDS.Size.CrossCertificate

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.Certificate
namespace DLDS.Size.CrossCertificate

theorem filtered_member_kept (keep : Vertex → _root_.DLDS.Flow.Routes.Route → Bool)
    (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route)
    (member : r ∈ _root_.DLDS.Flow.Certificate.row (DLDS.Size.Witness.filtered keep productionList d) v) : keep v r = true := by
  change r ∈ DLDS.Flow.Kernel.lookup (_root_.DLDS.Flow.Kernel.computedRows
    (DLDS.Size.Witness.filteredKernel keep productionList) d (d.NODES.length + 1)) v at member
  rw [_root_.DLDS.Flow.Kernel.computedRows, DLDS.Size.Witness.lookup_map_rows] at member
  split at member
  · exact (List.mem_filter.mp member).2
  · contradiction


theorem filtered_context_member (t : DLDS.NaturalDeduction.Tree) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (d : Graph) (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route)
    (member : r ∈ _root_.DLDS.Flow.Certificate.row (DLDS.Size.Witness.filtered (DLDS.Size.Witness.originalKeep t) productionList d) v) :
    _root_.DLDS.Flow.normalizeDep r.1 ∈ DLDS.Size.Witness.originalContexts t v :=
  (DLDS.Size.Witness.originalKeep_iff t v r).mp
    (filtered_member_kept _ _ _ _ _ member)

theorem normalize_set (dep : Dep) : (_root_.DLDS.Flow.normalizeDep dep).toFinset = dep.toFinset := by
  ext f
  simp only [List.mem_toFinset, mem_normalizeDep]

theorem filtered_dependency_bound (t : DLDS.NaturalDeduction.Tree) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (d : Graph) (v : Vertex) :
    (dependencySets (_root_.DLDS.Flow.Certificate.row (DLDS.Size.Witness.filtered (DLDS.Size.Witness.originalKeep t) productionList d) v)).card ≤
      ((DLDS.Size.Witness.originalContexts t v).map List.toFinset).toFinset.card := by
  apply Finset.card_le_card
  intro dep hd
  obtain ⟨r,hr,rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp hd)
  exact List.mem_toFinset.mpr (List.mem_map.mpr
    ⟨_root_.DLDS.Flow.normalizeDep r.1, filtered_context_member t productionList d v r hr, normalize_set r.1⟩)


theorem dependency_count_le_length (row : List _root_.DLDS.Flow.Routes.Route) :
    (dependencySets row).card ≤ row.length := by
  exact (List.toFinset_card_le _).trans_eq (List.length_map _)


end DLDS.Size.CrossCertificate

end
