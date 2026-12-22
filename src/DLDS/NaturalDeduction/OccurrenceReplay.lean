import DLDS.Compression.Input.TreeEncodingInvariants

 

section

open DLDS.Flow.Semantic DLDS.Flow.Routes
open DLDS.Flow.GridCertificateSoundness

namespace DLDS.Compression.HorizontalCompressionInput


@[simp] theorem mem_predsOf_iff (d : Graph) (start finish : Vertex) :
    start ∈ predsOf d finish ↔
      ∃ deduction ∈ d.EDGES,
        deduction.START = start ∧ deduction.END = finish := by
  simp only [predsOf, List.mem_eraseDups, List.mem_map,
    List.mem_filter, decide_eq_true_eq]
  constructor
  · rintro ⟨deduction, ⟨member, ends⟩, starts⟩
    exact ⟨deduction, member, starts, ends⟩
  · rintro ⟨deduction, member, starts, ends⟩
    exact ⟨deduction, ⟨member, ends⟩, starts⟩




end DLDS.Compression.HorizontalCompressionInput

end
section

open DLDS.Flow.Semantic DLDS.Flow.Routes
open DLDS.Flow.GridCertificateSoundness

namespace DLDS.Compression.HorizontalCompressionInput

lemma edgesBetween_eq_incoming (d : Graph) (start finish : Vertex) :
    edgesBetween d start finish =
      (Graph.neighborhood.incoming finish d).filter fun deduction =>
        decide (deduction.START = start) := by
  unfold edgesBetween
  rw [DLDS.Flow.Routes.incoming_eq_filter, List.filter_filter]
  apply List.filter_congr
  intro deduction member
  simp


@[simp] theorem encoded_intro_root_preds
    (alpha beta : Formula) (premise : DLDS.NaturalDeduction.Tree) (level next : Nat) :
    predsOf (encodedGraphAt (.intro alpha beta premise) level next)
        (encodeNDTreeAt (.intro alpha beta premise) level next).root =
      [(encodeNDTreeAt premise (level + 1) (next + 1)).root] := by
  change predsOf
      (dlds (encodeNDTreeAt (.intro alpha beta premise) level next).nodes
        (encodeNDTreeAt (.intro alpha beta premise) level next).edges []) _ = _
  rw [DLDS.Flow.Routes.predsOf_eq, encodeNDTreeAt_intro_root_incoming]
  rfl

theorem encoded_elim_roots_ne
    (major minor : DLDS.NaturalDeduction.Tree) (level next : Nat) :
    (encodeNDTreeAt major (level + 1) (next + 1)).root ≠
      (encodeNDTreeAt minor (level + 1)
        (encodeNDTreeAt major (level + 1) (next + 1)).next).root := by
  intro equal
  have numberEqual := congrArg Vertex.NUMBER equal
  simp [encodeNDTreeAt_next] at numberEqual
  have positive := major.nodeCount_pos
  omega

@[simp] theorem encoded_elim_root_preds
    (alpha beta : Formula) (major minor : DLDS.NaturalDeduction.Tree) (level next : Nat) :
    predsOf (encodedGraphAt (.elim alpha beta major minor) level next)
        (encodeNDTreeAt (.elim alpha beta major minor) level next).root =
      [(encodeNDTreeAt major (level + 1) (next + 1)).root,
       (encodeNDTreeAt minor (level + 1)
        (encodeNDTreeAt major (level + 1) (next + 1)).next).root] := by
  change predsOf
      (dlds (encodeNDTreeAt (.elim alpha beta major minor) level next).nodes
        (encodeNDTreeAt (.elim alpha beta major minor) level next).edges []) _ = _
  rw [DLDS.Flow.Routes.predsOf_eq, encodeNDTreeAt_elim_root_incoming]
  exact DLDS.Flow.Routes.eraseDups_pair (encoded_elim_roots_ne major minor level next)




theorem encodeNDTreeAt_nodes_nodup
    (tree : DLDS.NaturalDeduction.Tree) (level next : Nat) :
    (encodeNDTreeAt tree level next).nodes.Nodup := by
  apply List.Nodup.of_map Vertex.NUMBER
  exact encodeNDTreeAt_node_numbers_nodup tree level next


end DLDS.Compression.HorizontalCompressionInput

end
