import DLDS.Compression.Rules.Fusion
import DLDS.Compression.Rules.RulePlanContracts

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Compression.Fusion
namespace DLDS.Flow.Fusion
set_option maxHeartbeats 500000

theorem _root_.DLDS.Flow.Fusion.skipGuard {α : Type} (b : Bool) (message : String) (rest : Except String α) (x : α)
    (h : (if b then .error message else rest)=.ok x) : rest=.ok x := by
  cases b <;> simp_all


theorem matched_pair (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan d u v=.ok p) :
    u≠v ∧ u.LEVEL=v.LEVEL ∧ 0<u.LEVEL ∧ u.FORMULA=v.FORMULA := by
  by_cases guard : (u != v && u.LEVEL==v.LEVEL && 0<u.LEVEL && u.FORMULA==v.FORMULA)=true
  · simpa only [Bool.and_eq_true,bne_iff_ne,beq_iff_eq,decide_eq_true_eq,and_assoc] using guard
  · have failed := Bool.eq_false_iff.mpr guard
    simp only [DLDS.Compression.Contraction.plan,failed,Bool.not_false,ite_true] at matched
    contradiction

theorem matched_boundary (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan d u v=.ok p) : DLDS.Compression.ContractionAlgebra.PlanBoundary d u v p := by
  have pair := matched_pair d u v p matched
  have guard : (u != v && u.LEVEL==v.LEVEL && 0<u.LEVEL && u.FORMULA==v.FORMULA)=true := by
    simpa only [Bool.and_eq_true,bne_iff_ne,beq_iff_eq,decide_eq_true_eq,and_assoc] using pair
  rcases pair with ⟨different,sameLevel,positive,sameFormula⟩
  cases collapsed : u.COLLAPSED <;> cases rk : DLDS.Compression.Contraction.freshKind d v <;>
    cases lk : DLDS.Compression.Contraction.freshKind d u <;>
    simp only [DLDS.Compression.Contraction.plan,guard,Bool.not_true,Bool.false_eq_true,
      if_false,if_true,Bool.not_false,collapsed,rk,lk,Bind.bind,Except.bind,Pure.pure,Except.pure] at matched
  all_goals repeat' first
    | contradiction
    | (replace matched := _root_.DLDS.Flow.Fusion.skipGuard _ _ _ _ matched)
    | (replace matched := skipUnit _ _ _ matched)
    | (solve | injection matched with eq; subst p; constructor <;> simp_all only [Bool.false_eq_true,if_true,if_false,Bool.and_eq_true,Bool.not_eq_true,bne_iff_ne,beq_iff_eq])
    | (split at matched <;> try simp_all only [Bool.not_false,Bool.not_true,Bool.false_eq_true,if_false,if_true,dif_pos,dif_neg,
        Bind.bind,Except.bind,Pure.pure,Except.pure])

  all_goals
    injection matched with eq
    subst p
    constructor <;> simp_all only [Bool.false_eq_true,if_true,if_false,Bool.and_eq_true,Bool.not_eq_true,bne_iff_ne,beq_iff_eq]

theorem mapped_hypothesis (u v x : Vertex) (hyp : x.HYPOTHESIS=true) :
    (location u v x).HYPOTHESIS=true := by
  by_cases left : x=u <;> by_cases right : x=v <;>
    simp_all [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement]

theorem mapped_edge_member (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (separate : p.edgeCase=false) (distinct : u≠v)
    (left : p.leftOutgoing=_root_.DLDS.Compression.MixedEliminationContraction.outgoing d u)
    (right : _root_.DLDS.Compression.MixedEliminationContraction.outgoing d v=[p.rightOutgoing])
    (e : Deduction) (member : e∈d.EDGES) :
    transportDeduction u v p e∈(DLDS.Compression.Contraction.rewrite d u v p).EDGES := by
  simp only [DLDS.Compression.Contraction.rewrite,separate,Bool.false_eq_true,ite_false,List.mem_eraseDups,List.mem_map,List.mem_append]
  by_cases hu : e.START=u
  · have he : e∈p.leftOutgoing := by rw [left]; simp [_root_.DLDS.Compression.MixedEliminationContraction.outgoing,member,hu]
    refine ⟨_,Or.inr (Or.inl ⟨e,he,rfl⟩),?_⟩
    simp [transportDeduction,transportUse,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,separate,hu,
      location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement]
  · by_cases hv : e.START=v
    · have he : e∈_root_.DLDS.Compression.MixedEliminationContraction.outgoing d v := by simp [_root_.DLDS.Compression.MixedEliminationContraction.outgoing,member,hv]
      have same : e=p.rightOutgoing := by simpa only [right,List.mem_singleton] using he
      refine ⟨edge (DLDS.Compression.Contraction.replacement u v) p.rightOutgoing.END p.rightColour p.rightOutgoing.DEPENDENCY,
        Or.inr (Or.inr (List.mem_singleton_self _)),?_⟩
      rw [← same]
      simp [transportDeduction,transportUse,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,separate,hv,Ne.symm distinct,
        location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement]
    · refine ⟨e,Or.inl (by simp [member,hu,hv]),?_⟩
      simp [transportDeduction,transportUse,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,separate,hu,hv,location]


end DLDS.Flow.Fusion
