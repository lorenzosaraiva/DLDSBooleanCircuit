import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.Words

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
namespace DLDS.Compression.Ancestry.Uniform

theorem transformed_words_delivery (chosen : Prop) (f : ColourPath→ColourPath)
    (nil : f []=[]) (nil_only : ∀w,f w=[] → w=[])
    (ss tt : List (Seed Vertex))
    (included : ∀w,w∈ss.map Seed.word → f w∈tt.map Seed.word)
    (away : ¬chosen → tt≠[] → ss≠[])
    (address : chosen → [0]∈tt.map Seed.word)
    (e next z newz : Bool) (weaker : next=true → e=true)
    (empty_zero : e=true → z=true) (zero_kept : z=true → newz=true)
    (tail w : ColourPath) (prior : w∈DLDS.Flow.SeedFirstProduction.words e z tail ss) :
    ∃out∈DLDS.Flow.SeedFirstProduction.words next newz (f tail) tt,
      out=f w ∨ chosen ∧ f w=[] ∧ out=[0] := by
  rcases (word_mem_iff _ _ _ _ _).mp prior with ⟨wordEq,ordinary⟩|⟨zero,empty,seed⟩
  · subst w
    by_cases kept : f tail∈DLDS.Flow.SeedFirstProduction.words next newz (f tail) tt
    · exact ⟨f tail,kept,Or.inl rfl⟩
    · have noOrdinary : ¬(next=false ∨ newz=false ∨ f tail≠[] ∨ tt=[]) := by
        intro h
        exact kept ((word_mem_iff _ _ _ _ _).mpr (Or.inl ⟨rfl,h⟩))
      have inputEmpty : next=true := Bool.eq_true_of_not_eq_false (fun h=>noOrdinary (Or.inl h))
      have outputZero : newz=true := Bool.eq_true_of_not_eq_false (fun h=>noOrdinary (Or.inr (Or.inl h)))
      have outputEmpty : f tail=[] := by
        by_contra h
        exact noOrdinary (Or.inr (Or.inr (Or.inl h)))
      have nonempty : tt≠[] := fun h=>noOrdinary (Or.inr (Or.inr (Or.inr h)))
      have inputTail : tail=[] := nil_only tail outputEmpty
      have inputZero := empty_zero (weaker inputEmpty)
      have noSeeds : ss=[] := by simpa [weaker inputEmpty,inputZero,inputTail] using ordinary
      have selected : chosen := by
        by_contra h
        exact away h nonempty noSeeds
      exact ⟨[0],(word_mem_iff _ _ _ _ _).mpr (Or.inr ⟨outputZero,outputEmpty,address selected⟩),
        Or.inr ⟨selected,outputEmpty,rfl⟩⟩
  · refine ⟨f w,(word_mem_iff _ _ _ _ _).mpr (Or.inr ⟨zero_kept zero,?_,included w seed⟩),Or.inl rfl⟩
    simpa only [empty] using nil

end DLDS.Compression.Ancestry.Uniform
