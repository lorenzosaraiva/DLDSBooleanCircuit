import DLDS.Compression.SharingFamily.MDE
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.Words

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

theorem address_word_iff (d : Graph) (x : Vertex) (w : ColourPath) :
    w∈(addresses d x).map Seed.word ↔ ∃ a∈d.PATHS,a.END=x ∧ a.COLOURS=w := by
  constructor
  · intro h
    obtain ⟨seed,hs,hw⟩ := List.mem_map.mp h
    obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hs
    exact ⟨a,(List.mem_filter.mp ha).1,by simpa using (List.mem_filter.mp ha).2,hw⟩
  · rintro ⟨a,ha,he,hw⟩
    exact List.mem_map.mpr ⟨.addressed a.START a.COLOURS,
      List.mem_map.mpr ⟨a,List.mem_filter.mpr ⟨ha,by simpa using he⟩,rfl⟩,hw⟩

theorem words_membership_congr (ss tt : List (Seed Vertex))
    (same : ∀ w,w∈ss.map Seed.word ↔ w∈tt.map Seed.word) (e z : Bool) (tail w : ColourPath) :
    w∈DLDS.Flow.SeedFirstProduction.words e z tail ss ↔ w∈DLDS.Flow.SeedFirstProduction.words e z tail tt := by
  have empty : ss=[] ↔ tt=[] := by
    constructor
    · intro hs
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro seed ht
      have impossible := (same seed.word).mpr (List.mem_map.mpr ⟨seed,ht,rfl⟩)
      simp [hs] at impossible
    · intro ht
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro seed hs
      have impossible := (same seed.word).mp (List.mem_map.mpr ⟨seed,hs,rfl⟩)
      simp [ht] at impossible
  simp only [word_mem_iff,empty,same w]

theorem mde_fixed (u v x : Vertex) (xu : x≠u) (xv : x≠v) : mdeLoc u v x=x := by
  simp [mdeLoc,DLDS.Compression.MixedEliminationContraction.replaceEndpoint,xu,xv]


end DLDS.Compression.Ancestry.Uniform
