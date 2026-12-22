import DLDS.Compression.Input.TreeEncodingInvariants

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Flow.AuthorizedRunPayload


theorem encoded_height (t : DLDS.NaturalDeduction.Tree) (level next : Nat) :
    ∀ v ∈ (encodeNDTreeAt t level next).nodes, v.LEVEL ≤ level+t.height := by
  induction t generalizing level next with
  | hyp a =>
      intro v hv
      have eq : v = (encodeNDTreeAt (.hyp a) level next).root := List.mem_singleton.mp hv
      rw [eq]
      simp [DLDS.NaturalDeduction.Tree.height]
  | intro a b t ih =>
      intro v hv
      simp only [encodeNDTreeAt,List.mem_cons] at hv
      rcases hv with rfl | hv
      · simp [DLDS.NaturalDeduction.Tree.height]
      · have h := ih (level+1) (next+1) v hv
        simpa [DLDS.NaturalDeduction.Tree.height,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using h
  | elim a b t u iht ihu =>
      intro v hv
      simp only [encodeNDTreeAt,List.mem_cons,List.mem_append] at hv
      rcases hv with rfl | hv | hv
      · simp [DLDS.NaturalDeduction.Tree.height]
      · have h := iht (level+1) (next+1) v hv
        simp only [DLDS.NaturalDeduction.Tree.height]
        omega
      · have h := ihu (level+1) (encodeNDTreeAt t (level+1) (next+1)).next v hv
        simp only [DLDS.NaturalDeduction.Tree.height]
        omega

theorem encoded_edges (t : DLDS.NaturalDeduction.Tree) (level next : Nat) :
    (encodeNDTreeAt t level next).edges.length + 1 = t.nodeCount := by
  induction t generalizing level next with
  | hyp a => rfl
  | intro a b t ih => simp only [encodeNDTreeAt,List.length_cons,DLDS.NaturalDeduction.Tree.nodeCount]; rw [ih]
  | elim a b t u iht ihu =>
      have a := iht (level+1) (next+1)
      have b := ihu (level+1) (encodeNDTreeAt t (level+1) (next+1)).next
      simp only [encodeNDTreeAt,List.length_cons,List.length_append,DLDS.NaturalDeduction.Tree.nodeCount]
      omega


end DLDS.Flow.AuthorizedRunPayload
