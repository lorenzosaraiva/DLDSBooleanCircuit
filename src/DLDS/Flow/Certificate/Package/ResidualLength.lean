import DLDS.Size.Checker.EncodedFields

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
open DLDS.Flow.OccurrenceCoverage
namespace DLDS.Size.CompactProof

def lengthLimit (d : Graph) (n : Nat) := ∀ a ∈ d.PATHS, a.COLOURS.length ≤ n

theorem writer_length {s z u v} (write : Written s z u v) (n : Nat) (prior : lengthLimit s.graph n) :
    lengthLimit z.graph (n+2) := by
  cases write with
  | deduction p =>
    let f := location u v
    let change := transportDeduction u v p
    have word (a : Ancestral) (ha : a ∈ s.graph.PATHS) (w : ColourPath) (hw : w ∈ DLDS.Compression.Ancestry.words s.graph change a) :
        w.length ≤ n := (DLDS.Compression.Ancestry.Uniform.transport_word_length _ _ _ _ hw).le.trans (prior _ ha)
    have carry (a : Ancestral) (ha : a ∈ s.graph.PATHS) (b : Ancestral)
        (hb : b ∈ DLDS.Compression.Ancestry.carry s.graph change f a) : b.COLOURS.length ≤ n+2 := by
      obtain ⟨w,hw,rfl⟩ := List.mem_map.mp hb
      exact (word _ ha _ hw).trans (by omega)
    have side (x : Vertex) (kind : DLDS.Compression.Contraction.Kind) (b : Ancestral)
        (hb : b ∈ DLDS.Compression.Ancestry.side s.graph f change x kind) : b.COLOURS.length ≤ n+2 := by
      simp only [DLDS.Compression.Ancestry.side] at hb
      split at hb
      · contradiction
      · split at hb
        · obtain ⟨a,ha,hm⟩ := List.mem_flatMap.mp hb
          exact carry a (List.mem_filter.mp ha).1 _ hm
        · split at hb
          · simp only [List.mem_flatMap,List.mem_map] at hb
            obtain ⟨e,_,out,_,rfl⟩ := hb
            simp
          · simp only [List.mem_flatMap,List.mem_map] at hb
            obtain ⟨a,ha,e,_,w,hw,rfl⟩ := hb
            have h := word a (List.mem_filter.mp ha).1 w hw
            change w.length+1 ≤ n+2;omega
    intro b hb
    change b ∈ (DLDS.Compression.Ancestry.records s.graph u v p).eraseDups at hb
    simp only [List.mem_eraseDups,DLDS.Compression.Ancestry.records,List.mem_append,List.mem_flatMap] at hb
    rcases hb with (⟨a,ha,hb⟩|hb)|hb
    · exact carry a (List.mem_filter.mp ha).1 b hb
    · exact side _ _ b hb
    · exact side _ _ b hb
  | joint p e =>
    let fused := DLDS.Compression.Fan.applyPlan s u v p
    have fan (a : Ancestral) (ha : a ∈ fused.graph.PATHS) : a.COLOURS.length ≤ n+2 := by
      simp only [fused,DLDS.Compression.Fan.applyPlan,DLDS.Compression.Fan.graph,List.mem_eraseDups,List.mem_map,DLDS.Compression.Fan.records,List.mem_append] at ha
      obtain ⟨b,(h|h)|h,rfl⟩ := ha
      · exact (prior b (List.mem_filter.mp h).1).trans (by omega)
      · obtain ⟨a,hm,rfl⟩ := h
        have bound := prior a (List.mem_filter.mp hm).1
        change a.COLOURS.tail.length+1 ≤ n+2
        rw [List.length_tail];omega
      · obtain rfl := List.mem_singleton.mp h
        change 1 ≤ n+2;omega
    intro b hb
    change b ∈ (DLDS.Compression.JointRecolour.records fused.graph e).eraseDups at hb
    simp only [List.mem_eraseDups,DLDS.Compression.JointRecolour.records,List.mem_flatMap,List.mem_map] at hb
    obtain ⟨a,ha,w,hw,rfl⟩ := hb
    exact (DLDS.Compression.JointRecolour.image_length _ _ _ _ _ _ hw).le.trans (fan a ha)
  | source l r =>
    intro a ha
    simp only [mdeState,List.mem_eraseDups,List.mem_append,List.mem_map,DLDS.Compression.MixedEliminationContraction.rewrite] at ha
    rcases ha with ⟨b,hb,rfl⟩|⟨b,hb,rfl⟩
    · have h := prior b hb
      unfold DLDS.Compression.MixedEliminationContraction.rewriteAncestor
      split
      · change b.COLOURS.tail.length ≤ n+2;rw [List.length_tail];omega
      · split
        · change b.COLOURS.tail.length ≤ n+2;rw [List.length_tail];omega
        · exact h.trans (by omega)
    · exact (prior b hb).trans (by omega)


end DLDS.Size.CompactProof
