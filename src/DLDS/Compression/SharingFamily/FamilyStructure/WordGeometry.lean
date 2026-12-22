import DLDS.Compression.Rules.RuleClassAlgebra
import DLDS.Compression.SharingFamily.MDE
import DLDS.Flow.MixedDomain.Closure

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Flow
namespace DLDS.Compression.SharingFamily.Prefix

theorem side_fit (d : Graph) (x : Vertex) (kind : DLDS.Compression.Contraction.Kind)
    (out : Deduction) (c typ : Nat) (edgeCase : Bool)
    (levels : _root_.DLDS.Flow.UnitLevels d) (fit : WordFit d) (positive : 0<x.LEVEL)
    (a : Ancestral) (member : a∈DLDS.Compression.Contraction.sideAncestry d x kind out c typ edgeCase) :
    a.COLOURS.length≤a.END.LEVEL := by
  unfold DLDS.Compression.Contraction.sideAncestry at member
  dsimp only at member
  split at member
  · contradiction
  · split at member
    · obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp member
      obtain ⟨ho,he⟩ := List.mem_filter.mp ho
      have he : prior.END=x := by simpa using he
      have bound := fit prior ho
      simp only [he] at bound
      dsimp only
      split
      · simp only [List.length_cons,List.length_tail]; omega
      · exact bound
    · split at member
      · obtain ⟨e,he,rfl⟩ := List.mem_map.mp member
        obtain ⟨he,hx⟩ := List.mem_filter.mp he
        have hx : e.END=x := by simpa using hx
        have lev := levels e he
        simp only [hx] at lev
        change 2≤e.START.LEVEL
        omega
      · obtain ⟨prior,ho,inside⟩ := List.mem_flatMap.mp member
        obtain ⟨e,he,rfl⟩ := List.mem_map.mp inside
        obtain ⟨ho,hx⟩ := List.mem_filter.mp ho
        obtain ⟨he,ex⟩ := List.mem_filter.mp he
        have hx : prior.END=x := by simpa using hx
        have ex : e.END=x := by simpa using ex
        have bound := fit prior ho
        have lev := levels e he
        simp only [hx,ex] at bound lev
        dsimp only
        split <;> simp only [List.length_cons,List.length_tail] <;> omega

theorem deduction_fit (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (levels : _root_.DLDS.Flow.UnitLevels d) (fit : WordFit d)
    (same : u.LEVEL=v.LEVEL) (positive : 0<u.LEVEL) :
    WordFit (DLDS.Compression.Contraction.rewrite d u v p) := by
  intro a ha
  simp only [DLDS.Compression.Contraction.rewrite,List.mem_eraseDups,List.mem_map,List.mem_append] at ha
  obtain ⟨prior,member,rfl⟩ := ha
  have bound : prior.COLOURS.length≤prior.END.LEVEL := by
    rcases member with kept | left | right
    · exact fit prior (List.mem_filter.mp kept).1
    · exact side_fit d u _ _ _ _ _ levels fit positive prior left
    · exact side_fit d v _ _ _ _ _ levels fit (by omega) prior right
  simpa only [DLDS.Compression.Contraction.mapAncestor,DLDS.Compression.ContractionAlgebra.endpoint_level u v _ same] using bound

theorem mde_level (u v x : Vertex) (same : u.LEVEL=v.LEVEL) :
    (mdeLoc u v x).LEVEL=x.LEVEL := by
  by_cases hu : x=u <;> by_cases hv : x=v <;>
    simp_all [mdeLoc,DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.MixedEliminationContraction.replacement]

theorem mde_levels (d : Graph) (u v : Vertex) (left right : Deduction)
    (same : u.LEVEL=v.LEVEL) (before : _root_.DLDS.Flow.UnitLevels d) :
    _root_.DLDS.Flow.UnitLevels (DLDS.Compression.MixedEliminationContraction.rewrite d u v left right) := by
  intro e he
  simp only [DLDS.Compression.MixedEliminationContraction.rewrite,List.mem_eraseDups,List.mem_map] at he
  obtain ⟨prior,ho,rfl⟩ := he
  simpa only [DLDS.Compression.MixedEliminationContraction.rewriteDeduction,mde_level u v _ same] using before prior ho

theorem mde_fit (s : State) (u v : Vertex) (left right : Deduction)
    (same : u.LEVEL=v.LEVEL) (fit : WordFit s.graph)
    (ll : left.END.LEVEL+1=u.LEVEL) (rl : right.END.LEVEL+1=v.LEVEL) :
    WordFit (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v left right)).graph := by
  intro a ha
  simp only [mdeState,List.mem_eraseDups,List.mem_append,List.mem_map,DLDS.Compression.MixedEliminationContraction.rewrite] at ha
  rcases ha with ⟨prior,ho,rfl⟩ | ⟨prior,ho,rfl⟩
  · have bound := fit prior ho
    unfold DLDS.Compression.MixedEliminationContraction.rewriteAncestor
    split
    · rename_i h
      have eq : prior.END=v := by simpa using h
      simp only [List.length_tail]
      rw [eq] at bound
      omega
    · split
      · rename_i h
        have eq : prior.END=u := by
          simp only [Bool.and_eq_true,beq_iff_eq] at h
          exact h.2
        simp only [List.length_tail]
        rw [eq] at bound
        omega
      · simpa only [mde_level u v _ same] using bound
  · simpa only [mde_level u v _ same] using fit prior ho

end DLDS.Compression.SharingFamily.Prefix
