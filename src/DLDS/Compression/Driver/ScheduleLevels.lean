import DLDS.Compression.Input.TreeEncoding

 

open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness
open DLDS.Compression.HorizontalCompressionInput

namespace DLDS.Compression.CompressionInvariant


theorem encoded_nodes_level_lower (tree : DLDS.NaturalDeduction.Tree) (level next : Nat) :
    ∀ v ∈ (encodeNDTreeAt tree level next).nodes, level ≤ v.LEVEL := by
  induction tree generalizing level next with
  | hyp formula => simp [encodeNDTreeAt]
  | intro alpha beta premise ih =>
    intro v member
    simp only [encodeNDTreeAt, List.mem_cons] at member
    rcases member with equal | member
    · subst v
      exact Nat.le_refl _
    · have bound := ih (level + 1) (next + 1) v member
      omega
  | elim alpha beta major minor ihMajor ihMinor =>
    intro v member
    simp only [encodeNDTreeAt, List.mem_cons, List.mem_append] at member
    rcases member with equal | member | member
    · subst v
      exact Nat.le_refl _
    · have bound := ihMajor (level + 1) (next + 1) v member
      omega
    · have bound := ihMinor (level + 1) (encodeNDTreeAt major (level + 1) (next + 1)).next v member
      omega

theorem encoded_root_level_unique (tree : DLDS.NaturalDeduction.Tree) (level next : Nat) (v : Vertex)
    (member : v ∈ (encodeNDTreeAt tree level next).nodes) (same : v.LEVEL = level) :
    v = (encodeNDTreeAt tree level next).root := by
  cases tree with
  | hyp formula => simpa [encodeNDTreeAt] using member
  | intro alpha beta premise =>
    simp only [encodeNDTreeAt, List.mem_cons] at member
    rcases member with equal | member
    · exact equal
    · have bound := encoded_nodes_level_lower premise (level + 1) (next + 1) v member
      omega
  | elim alpha beta major minor =>
    simp only [encodeNDTreeAt, List.mem_cons, List.mem_append] at member
    rcases member with equal | member | member
    · exact equal
    · have bound := encoded_nodes_level_lower major (level + 1) (next + 1) v member
      omega
    · have bound := encoded_nodes_level_lower minor (level + 1)
        (encodeNDTreeAt major (level + 1) (next + 1)).next v member
      omega


end DLDS.Compression.CompressionInvariant
