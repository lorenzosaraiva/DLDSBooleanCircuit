import DLDS.Compression.Ancestry.ContractionRule

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Flow.AuthorizedColourWalk
namespace DLDS.Compression.Ancestry

theorem kept_record (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) (a : Ancestral)
    (member : a∈d.PATHS) (keep : (a.END != v && (p.leftKind==.extended || a.END != u))=true) :
    ∃ b∈(deductionGraph d u v p).PATHS,
      b.START=location u v a.START ∧ b.END=location u v a.END := by
  obtain ⟨w,hw⟩ := List.exists_mem_of_ne_nil _ (words_nonempty d (transportDeduction u v p) a)
  refine ⟨path (location u v a.START) (location u v a.END) w,?_,rfl,rfl⟩
  simp only [deductionGraph,List.mem_eraseDups,records,List.mem_append]
  exact Or.inl (Or.inl (List.mem_flatMap.mpr ⟨a,List.mem_filter.mpr ⟨member,keep⟩,
    List.mem_map.mpr ⟨w,hw,rfl⟩⟩))


theorem moved_record (d : Graph) (f : Vertex → Vertex) (change : Deduction → Deduction)
    (x : Vertex) (kind : DLDS.Compression.Contraction.Kind) (a : Ancestral) (e : Deduction)
    (derived : kind≠.extended ∧ kind≠.hypothesis)
    (member : a∈_root_.DLDS.Compression.MixedEliminationContraction.arriving d x) (input : e∈_root_.DLDS.Compression.MixedEliminationContraction.incoming d x) :
    ∃ w∈words d change a,
      path (f a.START) (f e.START) ((change e).COLOUR::w)∈side d f change x kind := by
  obtain ⟨w,hw⟩ := List.exists_mem_of_ne_nil _ (words_nonempty d change a)
  refine ⟨w,hw,?_⟩
  have ne := List.ne_nil_of_mem member
  simp only [side,beq_eq_false_iff_ne.mpr derived.1,beq_eq_false_iff_ne.mpr derived.2,
    Bool.false_eq_true,ite_false,List.isEmpty_iff,ne]
  exact List.mem_flatMap.mpr ⟨a,member,List.mem_flatMap.mpr ⟨e,input,List.mem_map.mpr ⟨w,hw,rfl⟩⟩⟩

theorem fresh_record (d : Graph) (f : Vertex → Vertex) (change : Deduction → Deduction)
    (x : Vertex) (kind : DLDS.Compression.Contraction.Kind) (e out : Deduction)
    (derived : kind≠.extended ∧ kind≠.hypothesis) (empty : _root_.DLDS.Compression.MixedEliminationContraction.arriving d x=[])
    (input : e∈_root_.DLDS.Compression.MixedEliminationContraction.incoming d x) (output : out∈_root_.DLDS.Compression.MixedEliminationContraction.outgoing d x) :
    path (f out.END) (f e.START) [(change e).COLOUR,(change out).COLOUR]∈side d f change x kind := by
  simp only [side,beq_eq_false_iff_ne.mpr derived.1,beq_eq_false_iff_ne.mpr derived.2,
    Bool.false_eq_true,ite_false,empty,List.isEmpty_nil,ite_true]
  exact List.mem_flatMap.mpr ⟨e,input,List.mem_map.mpr ⟨out,output,rfl⟩⟩

end DLDS.Compression.Ancestry
