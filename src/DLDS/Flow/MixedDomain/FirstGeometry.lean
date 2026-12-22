import DLDS.Compression.Input.TreeEncodingInvariants
import DLDS.Flow.MixedDomain.Transport

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Compression.Fusion DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Flow.First
set_option maxHeartbeats 1000000


theorem tree_outgoing_unique (t : DLDS.NaturalDeduction.Tree) (e f : Deduction)
    (he : e∈(ndTreeToGraph t).EDGES) (hf : f∈(ndTreeToGraph t).EDGES)
    (same : e.START=f.START) : e=f :=
  List.inj_on_of_nodup_map (encodeNDTreeAt_edge_starts_nodup t 0 1) he hf same


theorem matched_channels (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan d u v=.ok p) :
    p.leftColour=(if p.leftKind==.hypothesis || p.leftKind==.extended then 0 else 1) ∧
    p.rightColour=(if p.rightKind==.hypothesis && p.ruleType != 3 then 0
      else if u.COLLAPSED then DLDS.Compression.Contraction.nextColour p.leftOutgoing
      else if p.leftColour==0 then 1 else p.leftColour+1) := by
  have pair := DLDS.Flow.Fusion.matched_pair d u v p matched
  have guard : (u != v && u.LEVEL==v.LEVEL && 0<u.LEVEL && u.FORMULA==v.FORMULA)=true := by
    simpa only [Bool.and_eq_true,bne_iff_ne,beq_iff_eq,decide_eq_true_eq,and_assoc] using pair
  cases collapsed : u.COLLAPSED <;> cases rk : DLDS.Compression.Contraction.freshKind d v <;>
    cases lk : DLDS.Compression.Contraction.freshKind d u <;>
    simp only [DLDS.Compression.Contraction.plan,guard,Bool.not_true,Bool.false_eq_true,
      if_false,if_true,Bool.not_false,collapsed,rk,lk,Bind.bind,Except.bind,Pure.pure,Except.pure] at matched
  all_goals repeat' first
    | contradiction
    | (replace matched := _root_.DLDS.Flow.Fusion.skipGuard _ _ _ _ matched)
    | (replace matched := skipUnit _ _ _ matched)
    | (solve | injection matched with eq; subst p; simp_all)
    | (split at matched <;> try simp_all only [Bool.not_false,Bool.not_true,Bool.false_eq_true,if_false,if_true,dif_pos,dif_neg,
        Bind.bind,Except.bind,Pure.pure,Except.pure])


theorem fresh_derived_flag (d : Graph) (x : Vertex) (k : DLDS.Compression.Contraction.Kind)
    (kind : k=.introduction ∨ k=.elimination) (h : DLDS.Compression.Contraction.freshKind d x=some k) : x.HYPOTHESIS=false := by
  rcases kind with rfl|rfl <;> unfold DLDS.Compression.Contraction.freshKind at h
  all_goals repeat' first | contradiction | (split at h <;> simp_all)
  all_goals cases flag : x.HYPOTHESIS <;> simp_all


end DLDS.Flow.First
