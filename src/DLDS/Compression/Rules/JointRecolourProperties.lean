import DLDS.Compression.Rules.JointRecolour
import DLDS.Flow.MixedDomain.Closure
import DLDS.Flow.Routes.DependencyCoherence

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
namespace DLDS.Compression.JointRecolour

@[simp] theorem use_port (s : Deduction) (v : Vertex) (u : Use Vertex) :
    (useMap s v u).port=u.port := by simp only [useMap]; split <;> rfl

theorem use_edge (s : Deduction) (v : Vertex) (u : Use Vertex) :
    (useMap s v u).edge id v=edgeMap s (u.edge id v) := by
  simp only [useMap,edgeMap]
  split <;> rfl

theorem use_incoming (d : Graph) (s : Deduction) (v : Vertex) (u : Use Vertex)
    (member : u.edge id v ∈ Graph.neighborhood.incoming v d) :
    (useMap s v u).edge id v ∈ Graph.neighborhood.incoming v (graph d s) := by
  apply mem_incoming_of_mem_edges_end_eq
  · rw [use_edge]
    simp only [graph,List.mem_eraseDups,List.mem_map]
    exact ⟨u.edge id v,mem_incoming_mem_edges v d member,rfl⟩
  · rfl

theorem authorized (d : Graph) (s : Deduction) (v : Vertex) (p : Production)
    (before : authorizedB d v p=true) :
    authorizedB (graph d s) v (production (graph d s) s (v,p))=true := by
  have prior := before
  simp only [authorizedB,Bool.and_eq_true] at prior
  have inputs : ∀ u∈p.inputs, (useMap s v u).edge id v ∈ Graph.neighborhood.incoming v (graph d s) := by
    intro u hu
    exact use_incoming d s v u (of_decide_eq_true (List.all_eq_true.mp prior.1.2 u hu))
  have seeds : ((addresses (graph d s) v).all (seedBoundB (graph d s) v))=true :=
    List.all_eq_true.mpr (fun a ha => addresses_bound _ _ a ha)
  cases p with
  | hyp ss => simpa [production,authorizedB,typedB,Rule.inputs,Rule.seeds,seeds,seedBoundB] using prior.1.1
  | intro a u ss =>
      have hi := inputs u (by simp [Rule.inputs])
      simpa [production,authorizedB,typedB,Rule.inputs,Rule.seeds,seeds,hi] using prior.1.1
  | elim m n ss =>
      have hm := inputs m (by simp [Rule.inputs])
      have hn := inputs n (by simp [Rule.inputs])
      simpa [production,authorizedB,typedB,Rule.inputs,Rule.seeds,seeds,hm,hn] using prior.1.1


theorem coherent (state : State) (s : Deduction) (assignment : Vertex → Dep)
    (before : DLDS.Flow.AuthorizedDependencyCoherence.ProductionsCoherent state.productionList assignment) :
    DLDS.Flow.AuthorizedDependencyCoherence.ProductionsCoherent (apply state s).productionList assignment := by
  intro e he
  obtain ⟨⟨v,p⟩,hp,rfl⟩ := List.mem_map.mp he
  have prior := before (v,p) hp
  cases p <;> simpa [apply,production,DLDS.Flow.AuthorizedDependencyCoherence.Computes] using prior

theorem levels (d : Graph) (s : Deduction) (before : _root_.DLDS.Flow.UnitLevels d) :
    _root_.DLDS.Flow.UnitLevels (graph d s) := by
  intro e he
  simp only [graph,List.mem_eraseDups,List.mem_map] at he
  obtain ⟨prior,ho,rfl⟩ := he
  simpa using before prior ho

theorem record_image (d : Graph) (s : Deduction) (a : Ancestral)
    (member : a ∈ (graph d s).PATHS) :
    ∃ prior∈d.PATHS, a.START=prior.START ∧ a.END=prior.END ∧
      a.COLOURS ∈ images d s prior.END prior.COLOURS prior.START := by
  simp only [graph,records,List.mem_eraseDups,List.mem_flatMap,List.mem_map] at member
  obtain ⟨prior,ho,word,hw,rfl⟩ := member
  exact ⟨prior,ho,rfl,rfl,hw⟩

theorem paths_are_walks (d : Graph) (s : Deduction) :
    ∀ a∈(graph d s).PATHS,
      DLDS.Flow.AuthorizedColourWalk.Walk (graph d s) a.END a.COLOURS a.START := by
  intro a ha
  obtain ⟨prior,_,hs,he,hw⟩ := record_image d s a ha
  rw [hs,he]
  exact image_walk d s _ _ _ _ hw

theorem word_fit (d : Graph) (s : Deduction) (before : _root_.DLDS.Flow.UnitLevels d) :
    DLDS.Flow.WordFit (graph d s) := by
  intro a ha
  have bound := DLDS.Flow.AuthorizedColourWalk.level (levels d s before) (paths_are_walks d s a ha)
  omega

theorem retained_image (d : Graph) (s : Deduction) (a : Ancestral) (member : a∈d.PATHS)
    (word : ColourPath) (image : word∈images d s a.END a.COLOURS a.START) :
    path a.START a.END word ∈ (graph d s).PATHS := by
  simp only [graph,records,List.mem_eraseDups,List.mem_flatMap,List.mem_map]
  exact ⟨a,member,word,image,rfl⟩

theorem supported_preserves_record (d : Graph) (s : Deduction)
    (supported : supportedB d s=true) (a : Ancestral) (member : a∈d.PATHS) :
    ∃ word, path a.START a.END word∈(graph d s).PATHS ∧ word.length=a.COLOURS.length := by
  have nonempty := List.all_eq_true.mp supported a member
  have found : ∃ word, word∈images d s a.END a.COLOURS a.START := by
    cases h : images d s a.END a.COLOURS a.START with
    | nil => simp [h] at nonempty
    | cons x xs => exact ⟨x,by simp [h]⟩
  obtain ⟨word,hw⟩ := found
  exact ⟨word,retained_image d s a member word hw,image_length d s _ _ _ _ hw⟩


end DLDS.Compression.JointRecolour
