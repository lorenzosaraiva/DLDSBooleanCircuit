import DLDS.Compression.SharingFamily.Uniform.Fresh

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open scoped List
namespace DLDS.Compression.Ancestry.Uniform

theorem CollapseMap.pure_forward {d target u v fresh f change}
    (m : CollapseMap d target u v fresh f change) {x}
    (pure : pureHyp d x=true) (different : f x≠fresh) : pureHyp target (f x)=true := by
  apply pure_of_empty (m.hyp x (pure_empty pure).1)
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro e he
  obtain ⟨prior,ho,rfl⟩ := m.edges e (List.mem_filter.mp he).1
  have ending : f prior.END=f x := by simpa only [m.finish,beq_iff_eq] using (List.mem_filter.mp he).2
  have priorEnd : prior.END=x := (m.fixed (by simpa [ending] using different)).symm.trans (ending.trans (m.fixed different))
  exact pure_no_incoming pure prior ho priorEnd

def OrderedFrontier (d : Graph) : Prop := ∀ x∈d.NODES,x.COLLAPSED=true →
  ∀ p∈pending .mue d,x.LEVEL≤p.1.LEVEL

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_next_minimum {s u v rest name z}
    (head : pending .mue s.graph=(u,v)::rest) (chosen : next .mue s u v=some (name,z)) :
    ∀ p∈pending .mue z.graph,u.LEVEL≤p.1.LEVEL := by
  have selected := pending_pair .mue s.graph u v (by rw [head]; simp)
  obtain ⟨change,mapping⟩ := mue_next_map selected.2.2.1 selected.2.2.2.2 chosen
  have nodes : z.graph.NODES=(s.graph.NODES.filter fun a=>a != v).map (location u v) := by
    rw [(next_lists .mue s u v name z chosen).1]
    apply List.map_congr_left
    intro x hx
    have ne : x≠v := by simpa using (List.mem_filter.mp hx).2
    simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,ne]
  rintro ⟨a,b⟩ member
  change u.LEVEL≤a.LEVEL
  have raw : (a,b)∈DLDS.Compression.Adaptive.pairs z.graph.NODES := (List.mem_filter.mp (List.mem_mergeSort.mp member)).1
  rw [nodes] at raw
  obtain ⟨x,y,pair,hx,hy⟩ := pairs_map_preimage _ (location u v)
    (DLDS.Compression.Fan.location_level u v selected.2.2.2.1) (location_formula u v selected.2.2.2.2) a b raw
  have sub : (s.graph.NODES.filter fun a=>a != v) <+ s.graph.NODES := List.filter_sublist
  have priorPair := (pairs_sublist sub).subset pair
  have priorFacts := DLDS.Compression.Adaptive.pair_sound s.graph.NODES x y priorPair
  have leftLevel : a.LEVEL=x.LEVEL := (congrArg Vertex.LEVEL hx).symm.trans (DLDS.Compression.Fan.location_level u v selected.2.2.2.1 x)
  have rightLevel : b.LEVEL=y.LEVEL := (congrArg Vertex.LEVEL hy).symm.trans (DLDS.Compression.Fan.location_level u v selected.2.2.2.1 y)
  by_cases same : a.LEVEL=u.LEVEL
  · omega
  have notFresh : location u v x≠DLDS.Compression.Contraction.replacement u v := by
    intro eq
    have level := congrArg Vertex.LEVEL (hx.symm.trans eq)
    exact same level
  have notFreshRight : location u v y≠DLDS.Compression.Contraction.replacement u v := by
    intro eq
    have level := congrArg Vertex.LEVEL (hy.symm.trans eq)
    change b.LEVEL=u.LEVEL at level
    exact same (leftLevel.trans (priorFacts.2.2.2.1.trans (rightLevel.symm.trans level)))
  have eligible : ¬(pureHyp s.graph x=true ∧ pureHyp s.graph y=true) := by
    intro both
    exact mue_pair_eligible z.graph a b member
      ⟨by simpa [hx] using mapping.pure_forward both.1 notFresh,
       by simpa [hy] using mapping.pure_forward both.2 notFreshRight⟩
  have priorPending : (x,y)∈pending .mue s.graph := by
    apply List.mem_mergeSort.mpr
    apply List.mem_filter.mpr
    refine ⟨priorPair,?_⟩
    change (!(pureHyp s.graph x && pureHyp s.graph y))=true
    cases hx : pureHyp s.graph x <;> cases hy : pureHyp s.graph y <;> simp_all
  have least := DLDS.Compression.SharingFamily.Prefix.first_least .mue s.graph (u,v) rest head (x,y) priorPending
  simpa only [leftLevel] using least

theorem mue_next_frontier {s u v rest name z} (before : OrderedFrontier s.graph)
    (head : pending .mue s.graph=(u,v)::rest) (chosen : next .mue s u v=some (name,z)) : OrderedFrontier z.graph := by
  have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
  obtain ⟨change,mapping⟩ := mue_next_map pair.2.2.1 pair.2.2.2.2 chosen
  intro x hx collapsed p hp
  have least := mue_next_minimum head chosen p hp
  obtain ⟨prior,ho,eq⟩ := mapping.nodes x hx
  by_cases fresh : x=DLDS.Compression.Contraction.replacement u v
  · simpa [fresh,DLDS.Compression.Contraction.replacement] using least
  · have fixed : prior=x := (mapping.fixed (by simpa [eq] using fresh)).symm.trans eq
    have priorBound := before prior ho (by simpa [fixed] using collapsed) (u,v) (by rw [head]; simp)
    simpa [fixed] using Nat.le_trans priorBound least

theorem mue_action_frontier {s u v rest} (before : OrderedFrontier s.graph)
    (head : pending .mue s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action .mue s u v=some a) : OrderedFrontier a.next.graph := by
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mue_next_frontier before head h
    · contradiction

theorem mue_trace_frontier {s z} (trace : Trace .mue s z) (before : OrderedFrontier s.graph) : OrderedFrontier z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih => exact ih (mue_action_frontier before head a chosen)

theorem initial_frontier (k : Nat) : OrderedFrontier (initial k).graph := by
  intro x hx collapsed
  have fresh := DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph_nodes_uncollapsed (DLDS.Size.SharingFamily.tree k) x hx
  rw [fresh] at collapsed
  contradiction

theorem mue_above_fresh {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (member : (u,v)∈pending .mue s.graph)
    (x : Vertex) (listed : x∈s.graph.NODES) (above : u.LEVEL<x.LEVEL) : x.COLLAPSED=false := by
  cases flag : x.COLLAPSED with
  | false => rfl
  | true =>
    have bound := mue_trace_frontier trace (initial_frontier k) x listed flag (u,v) member
    change x.LEVEL≤u.LEVEL at bound
    omega

end DLDS.Compression.Ancestry.AncestrySchedule
