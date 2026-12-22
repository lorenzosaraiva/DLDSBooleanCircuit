import DLDS.Compression.SharingFamily.FamilyStructure.PreservationNumbers
import DLDS.Compression.SharingFamily.MDE

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Flow
open DLDS.Compression.CoherentQuotient (Presented)
namespace DLDS.Compression.SharingFamily.Preservation

theorem mapped_node (xs : List Vertex) (u v fresh x : Vertex)
    (left : u∈xs) (different : u≠v) (member : x∈xs) :
    (if x==u || x==v then fresh else x)∈
      (xs.filter fun y=>y != v).map (fun y=>if y==u then fresh else y) := by
  by_cases a : x=u
  · subst x; exact List.mem_map.mpr ⟨u,List.mem_filter.mpr ⟨left,by simpa using different⟩,by simp⟩
  · by_cases b : x=v
    · subst x; exact List.mem_map.mpr ⟨u,List.mem_filter.mpr ⟨left,by simpa using different⟩,by simp⟩
    · exact List.mem_map.mpr ⟨x,List.mem_filter.mpr ⟨member,by simpa using b⟩,by simp [a,b]⟩

theorem mde_node (s : State) (u v x : Vertex) (l r : Deduction)
    (left : u∈s.graph.NODES) (different : u≠v) (member : x∈s.graph.NODES) :
    mdeLoc u v x∈(mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph.NODES :=
  mapped_node _ _ _ _ _ left different member

theorem mde_input (s : State) (u v x : Vertex) (l r : Deduction) (input : Use Vertex)
    (member : input.edge id x∈Graph.neighborhood.incoming x s.graph) :
    (input.map (mdeLoc u v)).edge id (mdeLoc u v x)∈
      Graph.neighborhood.incoming (mdeLoc u v x) (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph := by
  apply mem_incoming_of_mem_edges_end_eq
  · simp only [mdeState,DLDS.Compression.MixedEliminationContraction.rewrite,List.mem_eraseDups,List.mem_map]
    exact ⟨input.edge id x,mem_incoming_mem_edges x s.graph member,rfl⟩
  · rfl

theorem mde_authorized (s : State) (u v : Vertex) (l r : Deduction)
    (same : u.FORMULA=v.FORMULA) (left : u∈s.graph.NODES) (different : u≠v)
    (before : DLDS.Compression.SharingActions.authorized s=true) :
    DLDS.Compression.SharingActions.authorized (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r))=true := by
  let z := mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)
  apply List.all_eq_true.mpr
  intro e he
  obtain ⟨⟨x,q⟩,hq,rfl⟩ := List.mem_map.mp he
  have prior := List.all_eq_true.mp before (x,q) hq
  simp only [Bool.and_eq_true,List.contains_iff_mem] at prior
  apply and_true.mpr
  refine ⟨List.contains_iff_mem.mpr (mde_node s u v x l r left different prior.1),?_⟩
  have guards := prior.2
  simp only [authorizedB,Bool.and_eq_true] at guards
  have inputs : ∀ input∈q.inputs, (input.map (mdeLoc u v)).edge id (mdeLoc u v x)∈
      Graph.neighborhood.incoming (mdeLoc u v x) z.graph := by
    intro input hi
    exact mde_input s u v x l r input (of_decide_eq_true (List.all_eq_true.mp guards.1.2 input hi))
  have seeds : (addresses z.graph (mdeLoc u v x)).all (seedBoundB z.graph (mdeLoc u v x))=true :=
    List.all_eq_true.mpr (fun a ha=>addresses_bound _ _ a ha)
  change authorizedB z.graph (mdeLoc u v x) _=true
  cases q with
  | hyp ss =>
    change authorizedB z.graph (mdeLoc u v x) (.hyp (.plain::addresses z.graph (mdeLoc u v x)))=true
    simp [authorizedB,typedB,Rule.inputs,Rule.seeds,seeds,seedBoundB,mde_hypothesis u v x guards.1.1]
  | intro a input ss =>
    change authorizedB z.graph (mdeLoc u v x) (.intro a (input.map (mdeLoc u v)) (addresses z.graph (mdeLoc u v x)))=true
    have hi := inputs input (by simp [Rule.inputs])
    have ht : typedB (mdeLoc u v x) (.intro a (input.map (mdeLoc u v)) (addresses z.graph (mdeLoc u v x)))=true := by
      simpa [typedB,Use.map,mde_formula u v same] using guards.1.1
    simpa [authorizedB,ht,Rule.inputs,Rule.seeds,seeds] using hi
  | elim m n ss =>
    change authorizedB z.graph (mdeLoc u v x) (.elim (m.map (mdeLoc u v)) (n.map (mdeLoc u v)) (addresses z.graph (mdeLoc u v x)))=true
    have hm := inputs m (by simp [Rule.inputs])
    have hn := inputs n (by simp [Rule.inputs])
    have ht : typedB (mdeLoc u v x) (.elim (m.map (mdeLoc u v)) (n.map (mdeLoc u v)) (addresses z.graph (mdeLoc u v x)))=true := by
      simpa [typedB,Use.map,mde_formula u v same] using guards.1.1
    simpa [authorizedB,ht,Rule.inputs,Rule.seeds,seeds] using And.intro hm hn

theorem mde_presented (s : State) (u v : Vertex) (l r : Deduction)
    (before : Presented s.graph s.productionList) :
    Presented (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph
      (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).productionList := by
  intro e he
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp he)
  obtain ⟨x,q,hq,input,hi,rfl⟩ := before prior ho
  refine ⟨mdeLoc u v x,_,List.mem_map.mpr ⟨(x,q),hq,rfl⟩,input.map (mdeLoc u v),?_,rfl⟩
  cases q with
  | hyp ss => simp [Rule.inputs] at hi
  | intro a input' ss =>
    have eq : input=input' := by simpa [Rule.inputs] using hi
    subst input; simp [Rule.map,Rule.inputs,mdeLoc]
  | elim m n ss =>
    have eq : input=m ∨ input=n := by simpa [Rule.inputs] using hi
    rcases eq with rfl|rfl <;> simp [Rule.map,Rule.inputs,mdeLoc]

theorem mde_attached (s : State) (u v : Vertex) (l r : Deduction)
    (left : u∈s.graph.NODES) (different : u≠v)
    (before : ∀ e∈s.graph.EDGES,e.START∈s.graph.NODES ∧ e.END∈s.graph.NODES) :
    ∀ e∈(mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph.EDGES,
      e.START∈(mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph.NODES ∧
      e.END∈(mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph.NODES := by
  intro e he
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp he)
  exact ⟨mde_node s u v _ l r left different (before prior ho).1,
    mde_node s u v _ l r left different (before prior ho).2⟩

end DLDS.Compression.SharingFamily.Preservation
