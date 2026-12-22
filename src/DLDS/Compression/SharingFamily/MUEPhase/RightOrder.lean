import DLDS.Compression.SharingFamily.MUEPhase.FreshKinds

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open scoped List
namespace DLDS.Compression.Ancestry.Uniform

theorem pair_siblings_order (xs : List Vertex) (nodup : xs.Nodup) (u w v : Vertex)
    (uw : (u,w)∈DLDS.Compression.Adaptive.pairs xs) (wv : (w,v)∈DLDS.Compression.Adaptive.pairs xs) :
    [(u,w),(u,v)]<+DLDS.Compression.Adaptive.pairs xs := by
  induction xs with
  | nil => simp [DLDS.Compression.Adaptive.pairs] at uw
  | cons x xs ih =>
    have nd := List.nodup_cons.mp nodup
    have uf := DLDS.Compression.Adaptive.pair_sound (x::xs) u w uw
    have wf := DLDS.Compression.Adaptive.pair_sound (x::xs) w v wv
    simp only [DLDS.Compression.Adaptive.pairs,List.mem_append] at uw wv
    rcases uw with first|tail
    · obtain ⟨y,hy,eq⟩ := List.mem_map.mp first
      have xu : x=u := congrArg Prod.fst eq
      have yw : y=w := congrArg Prod.snd eq
      rcases wv with firstWV|tailWV
      · obtain ⟨z,hz,eq'⟩ := List.mem_map.mp firstWV
        have xw : x=w := congrArg Prod.fst eq'
        exact False.elim (uf.2.2.1 (xu.symm.trans xw))
      · let pred := fun a : Vertex=>x != a && x.LEVEL==a.LEVEL && x.FORMULA==a.FORMULA
        have keepW : pred w=true := by simpa only [yw] using (List.mem_filter.mp hy).2
        have listedV := (DLDS.Compression.Adaptive.pair_sound xs w v tailWV).2.1
        have ne : x≠v := by intro eq; exact nd.1 (eq ▸ listedV)
        have keepV : pred v=true := by
          simp [pred,show u≠v by simpa only [xu] using ne,xu,uf.2.2.2.1,wf.2.2.2.1,uf.2.2.2.2,wf.2.2.2.2]
        have filtered : [w,v]<+xs.filter pred := by
          simpa [keepW,keepV] using (pair_vertices_order tailWV).filter pred
        have mapped : [(u,w),(u,v)]<+(xs.filter pred).map (fun a=>(x,a)) := by
          simpa only [List.map_cons,List.map_nil,xu] using filtered.map (fun a=>(x,a))
        exact mapped.trans (List.sublist_append_left _ _)
    · rcases wv with firstWV|tailWV
      · obtain ⟨y,hy,eq⟩ := List.mem_map.mp firstWV
        have xw : x=w := congrArg Prod.fst eq
        exact False.elim (nd.1 (xw ▸ (DLDS.Compression.Adaptive.pair_sound xs u w tail).2.1))
      · exact (ih nd.2 tail tailWV).trans (List.sublist_append_right _ _)

theorem pending_right_first (d : Graph) (nodup : d.NODES.Nodup)
    (u v : Vertex) (rest : List (Vertex×Vertex)) (head : pending .mue d=(u,v)::rest)
    (nonPure : pureHyp d u≠true) (w : Vertex) (earlier : (w,v)∈DLDS.Compression.Adaptive.pairs d.NODES) : w=u := by
  by_contra different
  have member : (u,v)∈pending .mue d := by rw [head]; simp
  have kept := List.mem_filter.mp (List.mem_mergeSort.mp member)
  have uf := DLDS.Compression.Adaptive.pair_sound d.NODES u v kept.1
  have wf := DLDS.Compression.Adaptive.pair_sound d.NODES w v earlier
  have uw : (u,w)∈DLDS.Compression.Adaptive.pairs d.NODES := by
    rcases DLDS.Compression.Adaptive.collision_pair d.NODES u w uf.1 wf.1 (Ne.symm different)
      (uf.2.2.2.1.trans wf.2.2.2.1.symm) (uf.2.2.2.2.trans wf.2.2.2.2.symm) with forward|back
    · exact forward
    · exact False.elim (pending_left_first d .mue nodup u v rest head w back)
  have ne : (u,w)≠(u,v) := by intro eq; exact wf.2.2.1 (congrArg Prod.snd eq)
  have notPure : pureHyp d u=false := Bool.eq_false_iff.mpr nonPure
  exact pending_not_before d .mue nodup (u,v) (u,w) rest head ne rfl kept.2
    (by simp [notPure]) (pair_siblings_order d.NODES nodup u w v uw earlier)

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_left_nonpure {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) : pureHyp s.graph u≠true := by
  intro pure
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have covered := (mue_trace_covered trace (initial_covered k).1 (initial_covered k).2).1
  obtain ⟨p,hp⟩ := covered_selected frame covered u pair.1
  obtain ⟨q,hq⟩ := covered_selected frame covered v pair.2.1
  have noInputs : p.inputs=[] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro input hi
    have edge := selected_edge hp input hi
    have inc : input.edge id u∈DLDS.Compression.MixedEliminationContraction.incoming s.graph u :=
      List.mem_filter.mpr ⟨edge,by simp [Use.edge]⟩
    simpa [(pure_empty pure).2] using inc
  have isolated := mue_trace_intro_levels trace (initial_intro_levels k)
  have noOther := body_types_empty_inputs (mue_body_types trace) v u q p hq.1 hp.1
    (pending_not_intro isolated member v (Or.inr rfl) q hq.1)
    (pending_not_intro isolated member u (Or.inl rfl) p hp.1) pair.2.2.2.2.symm noInputs
  have raw : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES := (List.mem_filter.mp (List.mem_mergeSort.mp member)).1
  have fresh := (trace_selection trace (initial_frame k) (initial_selection k).1 (initial_selection k).2).1 u v raw
  have flag := mue_selected_fresh_not_hyp trace head v (Or.inr rfl) fresh
  cases q with
  | hyp ss =>
    have hyp := (DLDS.Compression.SharingFamily.Preservation.and_true.mp (DLDS.Compression.SharingFamily.Preservation.and_true.mp hq.2).1).1
    simp [typedB,flag] at hyp
  | intro a input ss => simp [Rule.inputs] at noOther
  | elim m n ss => simp [Rule.inputs] at noOther

end DLDS.Compression.Ancestry.AncestrySchedule
