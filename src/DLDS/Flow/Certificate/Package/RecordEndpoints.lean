import DLDS.Compression.Ancestry.ContractionRule
import DLDS.Compression.Rules.FanGraph
import DLDS.Compression.SharingFamily.FamilyStructure.PreservationMDE

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Size.CompactProof

theorem deduction_records (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (hu : u ∈ s.graph.NODES) (ne : u ≠ v) (support : DLDS.Flow.PastErasure.GraphSupported s.graph) :
    ∀ a ∈ (DLDS.Compression.Ancestry.deduction s u v p).graph.PATHS,
      a.START ∈ (DLDS.Compression.Ancestry.deduction s u v p).graph.NODES ∧ a.END ∈ (DLDS.Compression.Ancestry.deduction s u v p).graph.NODES := by
  let d := s.graph
  let f := location u v
  let ns := (DLDS.Compression.Ancestry.deduction s u v p).graph.NODES
  have mapped (x : Vertex) (hx : x ∈ d.NODES) : f x ∈ ns :=
    DLDS.Compression.SharingFamily.Preservation.mapped_node _ _ _ _ _ hu ne hx
  let listed := fun (a : Ancestral) => a.START ∈ ns ∧ a.END ∈ ns
  have carry (a : Ancestral) (ha : a ∈ d.PATHS) (b : Ancestral)
      (hb : b ∈ DLDS.Compression.Ancestry.carry d (transportDeduction u v p) f a) : listed b := by
    obtain ⟨word,_,rfl⟩ := List.mem_map.mp hb
    exact ⟨mapped _ (support.2 a ha).1,mapped _ (support.2 a ha).2⟩
  have side (x : Vertex) (kind : DLDS.Compression.Contraction.Kind) (b : Ancestral)
      (hb : b ∈ DLDS.Compression.Ancestry.side d f (transportDeduction u v p) x kind) : listed b := by
    simp only [DLDS.Compression.Ancestry.side] at hb
    split at hb
    · contradiction
    · split at hb
      · obtain ⟨a,ha,hm⟩ := List.mem_flatMap.mp hb
        exact carry a (List.mem_filter.mp ha).1 _ hm
      · split at hb
        · simp only [List.mem_flatMap,List.mem_map] at hb
          obtain ⟨e,he,out,ho,rfl⟩ := hb
          exact ⟨mapped _ (support.1 out (List.mem_filter.mp ho).1).2,mapped _ (support.1 e (List.mem_filter.mp he).1).1⟩
        · simp only [List.mem_flatMap,List.mem_map] at hb
          obtain ⟨a,ha,e,he,word,_,rfl⟩ := hb
          exact ⟨mapped _ (support.2 a (List.mem_filter.mp ha).1).1,mapped _ (support.1 e (List.mem_filter.mp he).1).1⟩
  intro b hb
  change b ∈ (DLDS.Compression.Ancestry.records d u v p).eraseDups at hb
  simp only [List.mem_eraseDups,DLDS.Compression.Ancestry.records,List.mem_append,List.mem_flatMap] at hb
  rcases hb with (⟨a,ha,hb⟩|hb)|hb
  · exact carry a (List.mem_filter.mp ha).1 b hb
  · exact side _ _ b hb
  · exact side _ _ b hb

theorem joint_records (s : State) (u v : Vertex) (z : State) (chosen : joint s u v=some z)
    (hu : u ∈ s.graph.NODES) (hv : v ∈ s.graph.NODES) (ne : u ≠ v)
    (support : DLDS.Flow.PastErasure.GraphSupported s.graph) :
    z.graph.EDGES.Nodup ∧ ∀ a ∈ z.graph.PATHS, a.START ∈ z.graph.NODES ∧ a.END ∈ z.graph.NODES := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at chosen
  | ok p =>
    have member := (DLDS.Compression.Fan.plan_presentation s u v p hp).fresh
    have he : p.freshUse ∈ s.graph.EDGES := (DLDS.Compression.Fan.outgoing_member _ _ _ |>.mp (member ▸ List.mem_singleton_self _)).1
    let fs := DLDS.Compression.Fan.applyPlan s u v p
    have mapped (x : Vertex) (hx : x ∈ s.graph.NODES) : location u v x ∈ fs.graph.NODES :=
      DLDS.Compression.SharingFamily.Preservation.mapped_node _ _ _ _ _ hu ne hx
    have fan (b : Ancestral) (hb : b ∈ fs.graph.PATHS) : b.START ∈ fs.graph.NODES ∧ b.END ∈ fs.graph.NODES := by
      simp only [fs,DLDS.Compression.Fan.applyPlan,DLDS.Compression.Fan.graph,List.mem_eraseDups,List.mem_map,DLDS.Compression.Fan.records,List.mem_append] at hb
      obtain ⟨a,(kept|moved)|updated,rfl⟩ := hb
      · exact ⟨mapped _ (support.2 a (List.mem_filter.mp kept).1).1,mapped _ (support.2 a (List.mem_filter.mp kept).1).2⟩
      · obtain ⟨prior,ho,rfl⟩ := moved
        exact ⟨mapped _ (support.2 prior (List.mem_filter.mp ho).1).1,mapped _ hv⟩
      · obtain rfl := List.mem_singleton.mp updated
        exact ⟨mapped _ (support.1 _ he).2,mapped _ hv⟩
    have recolour (e : Deduction) :
        (DLDS.Compression.JointRecolour.apply fs e).graph.EDGES.Nodup ∧ ∀ a ∈ (DLDS.Compression.JointRecolour.apply fs e).graph.PATHS,
        a.START ∈ fs.graph.NODES ∧ a.END ∈ fs.graph.NODES := by
      refine ⟨DLDS.Flow.Semantic.List.eraseDups_nodup' _,?_⟩
      intro a ha
      change a ∈ (DLDS.Compression.JointRecolour.records fs.graph e).eraseDups at ha
      simp only [List.mem_eraseDups,DLDS.Compression.JointRecolour.records,List.mem_flatMap,List.mem_map] at ha
      obtain ⟨b,hb,w,_,rfl⟩ := ha
      exact fan b hb
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact recolour _

end DLDS.Size.CompactProof
