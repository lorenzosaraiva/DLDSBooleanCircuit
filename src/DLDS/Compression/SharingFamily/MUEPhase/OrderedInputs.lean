import DLDS.Compression.SharingFamily.MUEPhase.PairOrder
import DLDS.Compression.SharingFamily.Uniform.Fresh

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

 
def OrderedInputs (d : Graph) : Prop :=
  ∀ a b,(a,b)∈DLDS.Compression.Adaptive.pairs d.NODES →
    ∀ e∈d.EDGES,e.END=b →
      ∃ g∈d.EDGES,g.END=a ∧ (g.START,e.START)∈DLDS.Compression.Adaptive.pairs d.NODES

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem next_location_nodes {s u v name z} (chosen : next .mue s u v=some (name,z)) :
    z.graph.NODES=(s.graph.NODES.filter fun a=>a != v).map (location u v) := by
  rw [(next_lists .mue s u v name z chosen).1]
  apply List.map_congr_left
  intro x hx
  have ne : x≠v := by simpa using (List.mem_filter.mp hx).2
  simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,ne]

theorem mue_next_ordered_inputs {k s u v rest name z} (frame : Frame k s)
    (rightFresh : RightFresh s.graph.NODES) (before : OrderedInputs s.graph)
    (head : pending .mue s.graph=(u,v)::rest) (chosen : next .mue s u v=some (name,z)) :
    OrderedInputs z.graph := by
  have selected := pending_pair .mue s.graph u v (by rw [head]; simp)
  obtain ⟨change,mapping⟩ := mue_next_map selected.2.2.1 selected.2.2.2.2 chosen
  have nodes := next_location_nodes chosen
  have afterFresh := next_right_fresh frame rightFresh head chosen
  intro a b pair e he target
  have fresh := afterFresh a b pair
  have notReplacement : b≠DLDS.Compression.Contraction.replacement u v := by
    intro eq
    simp [eq,DLDS.Compression.Contraction.replacement] at fresh
  have priorPair := pair
  rw [nodes] at priorPair
  obtain ⟨aa,bb,filtered,ha,hb⟩ := pairs_map_preimage _ (location u v)
    (DLDS.Compression.Fan.location_level u v selected.2.2.2.1)
    (location_formula u v selected.2.2.2.2) a b priorPair
  have raw := (pairs_sublist List.filter_sublist).subset filtered
  have bbEq : bb=b := (mapping.fixed (by simpa [hb] using notReplacement)).symm.trans hb
  subst bb
  obtain ⟨prior,hold,rfl⟩ := mapping.edges e he
  have endEq : prior.END=b :=
    (mapping.fixed (by simpa only [← mapping.finish prior,target] using notReplacement)).symm.trans
      ((mapping.finish prior).symm.trans target)
  have nonPure : pureHyp s.graph b≠true := by
    intro pure
    have member : prior∈DLDS.Compression.MixedEliminationContraction.incoming s.graph b := by simp [DLDS.Compression.MixedEliminationContraction.incoming,hold,endEq]
    simpa [(pure_empty pure).2] using member
  have pendingPair : (aa,b)∈pending .mue s.graph := by
    apply List.mem_mergeSort.mpr
    apply List.mem_filter.mpr
    exact ⟨raw,by simp [nonPure]⟩
  have least := DLDS.Compression.SharingFamily.Prefix.first_least .mue s.graph (u,v) rest head (aa,b) pendingPair
  change u.LEVEL≤aa.LEVEL at least
  have priorFacts := DLDS.Compression.Adaptive.pair_sound s.graph.NODES aa b raw
  obtain ⟨g,hg,ge,premises⟩ := before aa b raw prior hold endEq
  have gLevel := frame.levels g hg
  have eLevel := frame.levels prior hold
  have aboveG : u.LEVEL<g.START.LEVEL := by rw [ge] at gLevel; omega
  have aboveE : u.LEVEL<prior.START.LEVEL := by rw [endEq] at eLevel; omega
  have gU : g.START≠u := by intro eq; rw [eq] at aboveG; omega
  have gV : g.START≠v := by intro eq; rw [eq] at aboveG; omega
  have eU : prior.START≠u := by intro eq; rw [eq] at aboveE; omega
  have eV : prior.START≠v := by intro eq; rw [eq] at aboveE; omega
  have fixedG : location u v g.START=g.START := by simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,gU,gV]
  have fixedE : location u v prior.START=prior.START := by simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,eU,eV]
  refine ⟨change g,mapping.member g hg,by rw [mapping.finish,ge,ha],?_⟩
  rw [mapping.start,mapping.start,nodes]
  exact pair_map_kept (location u v)
    (pair_filter_kept (fun x=>x != v) premises (by simpa) (by simpa))
    (by simpa only [fixedG,fixedE] using (DLDS.Compression.Adaptive.pair_sound _ _ _ premises).2.2.1)
    (DLDS.Compression.Fan.location_level u v selected.2.2.2.1)
    (location_formula u v selected.2.2.2.2)

theorem mue_action_ordered_inputs {k s u v rest} (frame : Frame k s)
    (rightFresh : RightFresh s.graph.NODES) (before : OrderedInputs s.graph)
    (head : pending .mue s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action .mue s u v=some a) : OrderedInputs a.next.graph := by
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mue_next_ordered_inputs frame rightFresh before head h
    · contradiction


end DLDS.Compression.Ancestry.AncestrySchedule
