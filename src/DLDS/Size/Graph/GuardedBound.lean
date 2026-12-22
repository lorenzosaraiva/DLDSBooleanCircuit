import DLDS.Compression.Driver.ClosedAcceptance


open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Size.GraphSymbolSize
namespace DLDS.Compression


theorem separated_of_no_pending (d : Graph) (_nodup : d.NODES.Nodup)
    (empty : pending .mde d = []) : Roles d :=
  (DLDS.Compression.Adaptive.normal_iff d).mp (DLDS.Compression.SharingFamily.mde_pending_normal d empty)


end DLDS.Compression
