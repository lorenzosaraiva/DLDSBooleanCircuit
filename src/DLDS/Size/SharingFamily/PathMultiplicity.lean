import DLDS.Compression.ContractionScan.Sharing
import DLDS.Flow.ColouredGraphSize.Counts

namespace DLDS.Size.SharingFamily

theorem compressPairwise_path_multiplicity (k : Nat) :
    ColouredGraphSize.PathMultiplicity (DLDS.Compression.compressPairwise (tree k))
      (((3*k+2)*(4*k+2))^2*(3*k+2)^2) := by
  rw [compressPairwise_output]
  intro u v
  exact (Finset.card_image_le.trans (Finset.card_filter_le ..)).trans
    ((List.toFinset_card_le _).trans (DLDS.Size.SharingPaths.combinedRoutes_ancestry_bound k))

theorem compressed_path_multiplicity (k : Nat) :
    ColouredGraphSize.PathMultiplicity (DLDS.Compression.compress (tree k))
      (((3*k+2)*(4*k+2))^2*(3*k+2)^2) := by
  rw [compressed_output]
  intro u v
  exact (Finset.card_image_le.trans (Finset.card_filter_le ..)).trans
    ((List.toFinset_card_le _).trans (DLDS.Size.SharingPaths.combinedRoutes_ancestry_bound k))
end DLDS.Size.SharingFamily
