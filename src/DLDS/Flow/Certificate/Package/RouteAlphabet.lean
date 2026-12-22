import DLDS.Flow.Certificate.Package.ResidualLength
import DLDS.Compression.Export.CompactWordSpace

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Size.CrossCertificate
namespace DLDS.Size.CompactProof
abbrev wordsUpTo (B j : Nat) := (DLDS.Flow.Compact.wordSpace (List.range B) j).toFinset

theorem words_member (B j : Nat) (w : ColourPath) (len : w.length≤j) (letters : ∀ c ∈ w, c<B) :
    w ∈ wordsUpTo B j := List.mem_toFinset.mpr (DLDS.Flow.Compact.wordSpace_member _ j w len
      (fun c hc => List.mem_range.mpr (letters c hc)))

theorem words_card (B j : Nat) : (wordsUpTo B j).card ≤ (B+1)^j :=
  (List.toFinset_card_le _).trans (by simpa using DLDS.Flow.Compact.wordSpace_length (List.range B) j)


end DLDS.Size.CompactProof
