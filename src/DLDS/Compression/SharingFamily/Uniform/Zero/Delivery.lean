import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.Words

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
namespace DLDS.Compression.Ancestry.Uniform

def ZeroVariant (chosen : Prop) (prior updated : _root_.DLDS.Flow.Routes.Route) : Prop :=
  updated.1=prior.1 ∧ (updated.2=prior.2 ∨ chosen ∧ prior.2=[] ∧ updated.2=[0])

theorem zero_variant_refl (chosen : Prop) (r : _root_.DLDS.Flow.Routes.Route) : ZeroVariant chosen r r := ⟨rfl,Or.inl rfl⟩

theorem zero_variant_empty {chosen : Prop} {prior updated : _root_.DLDS.Flow.Routes.Route} (variant : ZeroVariant chosen prior updated)
    (empty : updated.2.isEmpty=true) : prior.2.isEmpty=true := by
  rcases variant.2 with same|⟨_,before,after⟩
  · simpa only [same] using empty
  · simp [before]

theorem cross_label_weaken (u next : Use Vertex) (colour : next.colour=u.colour)
    (label : next.label=[] ∨ next.label=u.label) (r : _root_.DLDS.Flow.Routes.Route) (tail : ColourPath)
    (prior : cross u r=some tail) : cross next r=some tail := by
  rcases label with wildcard|same
  · unfold cross at prior
    split at prior
    · simpa [cross,wildcard,colour] using prior
    · contradiction
  · simpa only [cross,colour,same] using prior

theorem zero_variant_cross {chosen : Prop} (u next : Use Vertex) (colour : next.colour=u.colour)
    (label : next.label=[] ∨ next.label=u.label) (prior updated : _root_.DLDS.Flow.Routes.Route) (tail : ColourPath)
    (variant : ZeroVariant chosen prior updated) (crossed : cross u prior=some tail) : cross next updated=some tail := by
  apply cross_label_weaken u next colour label updated tail
  rcases variant with ⟨deps,same|⟨_,before,after⟩⟩
  · have eq : updated=prior := Prod.ext deps same
    simpa only [eq] using crossed
  · simpa only [cross,deps,before,after] using crossed

theorem words_empty_weaken (e next z : Bool) (tail : ColourPath) (ss : List (Seed Vertex))
    (weaker : next=true → e=true) : DLDS.Flow.SeedFirstProduction.words e z tail ss ⊆ DLDS.Flow.SeedFirstProduction.words next z tail ss := by
  cases next with
  | false =>
    intro w hw
    rcases (word_mem_iff _ _ _ _ _).mp hw with ⟨rfl,_⟩|seed
    · exact ordinary_nonempty_input z _ ss
    · exact (word_mem_iff _ _ _ _ _).mpr (Or.inr seed)
  | true => simpa only [weaker rfl] using (List.Subset.refl (DLDS.Flow.SeedFirstProduction.words true z tail ss))

theorem zero_words_delivery (chosen : Prop) (ss tt : List (Seed Vertex))
    (included : ss.map Seed.word ⊆ tt.map Seed.word)
    (away : ¬chosen → ∀w,w∈tt.map Seed.word → w∈ss.map Seed.word)
    (address : chosen → [0]∈tt.map Seed.word) (e next z : Bool) (weaker : next=true → e=true)
    (tail w : ColourPath) (prior : w∈DLDS.Flow.SeedFirstProduction.words e z tail ss) :
    ∃out∈DLDS.Flow.SeedFirstProduction.words next z tail tt,out=w ∨ chosen ∧ w=[] ∧ out=[0] := by
  have before := words_empty_weaken e next z tail ss weaker prior
  by_cases kept : w∈DLDS.Flow.SeedFirstProduction.words next z tail tt
  · exact ⟨w,kept,Or.inl rfl⟩
  · have lost := (updated_seed_loss_iff ss tt included next z tail w before).mp kept
    have selected : chosen := by
      by_contra no
      obtain ⟨seed,hs⟩ := List.exists_mem_of_ne_nil tt lost.2.2.2.2.2.1
      have oldseed := away no seed.word (List.mem_map.mpr ⟨seed,hs,rfl⟩)
      simpa only [lost.2.2.2.2.1,List.map_nil,List.not_mem_nil] using oldseed
    refine ⟨[0],(word_mem_iff _ _ _ _ _).mpr (Or.inr ⟨lost.2.1,lost.2.2.1,address selected⟩),?_⟩
    exact Or.inr ⟨selected,lost.2.2.2.1,rfl⟩

end DLDS.Compression.Ancestry.Uniform
