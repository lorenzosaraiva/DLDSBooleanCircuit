import DLDS.Compression.SharingFamily.MUEPhase.BodySchema

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.Ancestry DLDS.Compression.Ancestry.Uniform
namespace DLDS.Size.SharingPaths

theorem atom_consumers (i : Nat) (b : BodySchema)
    (member : DLDS.Size.SharingFamily.atom i∈b.inputs.map Prod.snd) :
    b=.outer i ∨ b=.inner i := by
  cases b with
  | base => simp [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs] at member
  | function j => simp [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs] at member
  | outer j =>
    simp only [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs,List.map_cons,List.map_nil,List.mem_cons,List.not_mem_nil,or_false] at member
    rcases member with eq | eq
    · cases eq
    · have same := DLDS.Size.SharingFamily.atom_injective eq
      subst j
      exact Or.inl rfl
  | inner j =>
    simp only [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs,List.map_cons,List.map_nil,List.mem_cons,List.not_mem_nil,or_false] at member
    rcases member with eq | eq
    · cases eq
    · have same := DLDS.Size.SharingFamily.atom_injective eq
      subst j
      exact Or.inr rfl

theorem partial_consumers (i : Nat) (b : BodySchema)
    (member : (DLDS.Size.SharingFamily.atom i >> DLDS.Size.SharingFamily.atom (i+1))∈b.inputs.map Prod.snd) :
    b=.outer i := by
  cases b with
  | base => simp [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs] at member
  | function j => simp [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs] at member
  | outer j =>
    simp only [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs,List.map_cons,List.map_nil,List.mem_cons,List.not_mem_nil,or_false] at member
    rcases member with eq | eq
    · have same := DLDS.Size.SharingFamily.atom_injective (Formula.implication.inj eq).1
      subst j; rfl
    · cases eq
  | inner j =>
    simp only [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs,List.map_cons,List.map_nil,List.mem_cons,List.not_mem_nil,or_false] at member
    rcases member with eq | eq
    · have impossible := (Formula.implication.inj eq).2
      cases impossible
    · cases eq

theorem function_consumers (i : Nat) (b : BodySchema)
    (member : DLDS.Size.SharingFamily.function i∈b.inputs.map Prod.snd) :
    b=.inner i := by
  cases b with
  | base => simp [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs] at member
  | function j => simp [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs] at member
  | outer j =>
    simp only [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs,List.map_cons,List.map_nil,List.mem_cons,List.not_mem_nil,or_false] at member
    rcases member with eq | eq
    · have impossible := (Formula.implication.inj eq).2
      cases impossible
    · cases eq
  | inner j =>
    simp only [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs,List.map_cons,List.map_nil,List.mem_cons,List.not_mem_nil,or_false] at member
    rcases member with eq | eq
    · have same := DLDS.Size.SharingFamily.function_injective eq
      subst j; rfl
    · cases eq

theorem two_consumer_shapes (f : Formula) (a : BodySchema)
    (member : f∈a.inputs.map Prod.snd) :
    ∃ x y : BodySchema, ∀ b : BodySchema, f∈b.inputs.map Prod.snd → b=x ∨ b=y := by
  cases a with
  | base => simp [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs] at member
  | function j => simp [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs] at member
  | outer i =>
    simp only [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs,List.map_cons,List.map_nil,List.mem_cons,List.not_mem_nil,or_false] at member
    rcases member with rfl | rfl
    · exact ⟨.outer i,.outer i,fun b hb => Or.inl (partial_consumers i b hb)⟩
    · exact ⟨.outer i,.inner i,atom_consumers i⟩
  | inner i =>
    simp only [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs,List.map_cons,List.map_nil,List.mem_cons,List.not_mem_nil,or_false] at member
    rcases member with rfl | rfl
    · exact ⟨.inner i,.inner i,fun b hb => Or.inl (function_consumers i b hb)⟩
    · exact ⟨.outer i,.inner i,atom_consumers i⟩

end DLDS.Size.SharingPaths
