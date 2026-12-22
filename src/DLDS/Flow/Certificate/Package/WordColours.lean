import DLDS.Compression.DistinctUses.ColourPreservation

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Flow.Compact (Colours)
namespace DLDS.Size.CompactProof
def wordColours (d : Graph) (n : Nat) := ∀ a ∈ d.PATHS, ∀ c ∈ a.COLOURS, c ≤ n

theorem image_colours (d : Graph) (f : Deduction → Deduction) (n : Nat)
    (bound : ∀ e ∈ d.EDGES, (f e).COLOUR ≤ n) (x : Vertex) (w : ColourPath) (y : Vertex)
    (out : ColourPath) (ho : out ∈ DLDS.Compression.Ancestry.images d f x w y) : ∀ c ∈ out, c ≤ n := by
  induction w generalizing x out with
  | nil =>
    simp only [DLDS.Compression.Ancestry.images] at ho
    split at ho
    · obtain rfl := List.mem_singleton.mp ho
      simp
    · contradiction
  | cons c tail ih =>
    simp only [DLDS.Compression.Ancestry.images,List.mem_flatMap,List.mem_map,List.mem_filter] at ho
    obtain ⟨e,⟨he,_⟩,z,hz,rfl⟩ := ho
    intro a ha
    rcases List.mem_cons.mp ha with rfl|ht
    · exact bound _ he
    · exact ih _ _ hz _ ht

theorem deduction_word_colours (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) (n : Nat)
    (edges : Colours s.graph n) (prior : wordColours s.graph n) (channels : DLDS.Compression.DistinctUses.PlanColours p n) :
    wordColours (DLDS.Compression.Ancestry.deduction s u v p).graph (n+2) := by
  let change := transportDeduction u v p
  have eb (e : Deduction) (he : e ∈ s.graph.EDGES) : (change e).COLOUR ≤ n+2 := by
    have ch := channels
    have h := edges e he
    simp only [change,transportDeduction,transportUse]
    rcases ch with ⟨h₁,h₂,_⟩
    split_ifs <;> omega
  have words (a : Ancestral) (ha : a ∈ s.graph.PATHS) (w : ColourPath) (hw : w ∈ DLDS.Compression.Ancestry.words s.graph change a) :
      ∀ c ∈ w, c ≤ n+2 := by
    simp only [DLDS.Compression.Ancestry.words] at hw
    split at hw
    · obtain rfl := List.mem_singleton.mp hw
      exact fun c hc => (prior _ ha c hc).trans (by omega)
    · exact image_colours _ _ _ eb _ _ _ _ hw
  let f := location u v
  have carry (a : Ancestral) (ha : a ∈ s.graph.PATHS) (b : Ancestral)
      (hb : b ∈ DLDS.Compression.Ancestry.carry s.graph change f a) : ∀ c ∈ b.COLOURS, c ≤ n+2 := by
    obtain ⟨word,h,rfl⟩ := List.mem_map.mp hb
    exact words _ ha _ h
  have side (x : Vertex) (kind : DLDS.Compression.Contraction.Kind) (b : Ancestral)
      (hb : b ∈ DLDS.Compression.Ancestry.side s.graph f change x kind) : ∀ c ∈ b.COLOURS, c ≤ n+2 := by
    simp only [DLDS.Compression.Ancestry.side] at hb
    split at hb
    · contradiction
    · split at hb
      · obtain ⟨a,ha,hm⟩ := List.mem_flatMap.mp hb
        exact carry a (List.mem_filter.mp ha).1 _ hm
      · split at hb
        · simp only [List.mem_flatMap,List.mem_map] at hb
          obtain ⟨e,he,out,ho,rfl⟩ := hb
          intro c hc
          rcases List.mem_cons.mp hc with rfl|h
          · exact eb _ (List.mem_filter.mp he).1
          · obtain rfl := List.mem_singleton.mp h
            exact eb _ (List.mem_filter.mp ho).1
        · simp only [List.mem_flatMap,List.mem_map] at hb
          obtain ⟨a,ha,e,he,w,hw,rfl⟩ := hb
          intro c hc
          rcases List.mem_cons.mp hc with rfl|ht
          · exact eb _ (List.mem_filter.mp he).1
          · exact words a (List.mem_filter.mp ha).1 w hw _ ht
  intro b hb
  change b ∈ (DLDS.Compression.Ancestry.records s.graph u v p).eraseDups at hb
  simp only [List.mem_eraseDups,DLDS.Compression.Ancestry.records,List.mem_append,List.mem_flatMap] at hb
  rcases hb with (⟨a,ha,hb⟩|hb)|hb
  · exact carry a (List.mem_filter.mp ha).1 b hb
  · exact side _ _ b hb
  · exact side _ _ b hb

theorem moved_word_colours (s : State) (u v : Vertex) (l r : Deduction) (n : Nat) (prior : wordColours s.graph n) :
    wordColours (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph (n+2) := by
  intro a ha
  simp only [mdeState,List.mem_eraseDups,List.mem_append,List.mem_map,DLDS.Compression.MixedEliminationContraction.rewrite] at ha
  rcases ha with ⟨b,hb,rfl⟩|⟨b,hb,rfl⟩
  · unfold DLDS.Compression.MixedEliminationContraction.rewriteAncestor
    split
    · exact fun c hc => (prior _ hb c (List.mem_of_mem_tail hc)).trans (by omega)
    · split
      · exact fun c hc => (prior _ hb c (List.mem_of_mem_tail hc)).trans (by omega)
      · exact fun c hc => (prior _ hb c hc).trans (by omega)
  · exact fun c hc => (prior _ hb c hc).trans (by omega)

theorem realized_word_colours (d : Graph) (n : Nat) (realized : DLDS.Compression.Ancestry.Realized d) (edges : Colours d n) :
    wordColours d n := by
  have walk {x w y} (z : DLDS.Flow.AuthorizedColourWalk.Walk d x w y) : ∀ c ∈ w, c ≤ n := by
    induction z with
    | nil => simp
    | @cons e word y he rest ih =>
      intro c hc
      rcases List.mem_cons.mp hc with rfl|ht
      · exact edges e he
      · exact ih _ ht
  exact fun a ha => walk (realized a ha)
end DLDS.Size.CompactProof
