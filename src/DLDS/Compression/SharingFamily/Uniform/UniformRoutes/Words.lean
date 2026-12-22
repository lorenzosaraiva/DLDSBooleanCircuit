import DLDS.Flow.SeedFirst.Selection

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Compression.Ancestry.Uniform

/-- Exact Priority admission, including suppression and the ordinary tail. -/
theorem word_mem_iff (e z : Bool) (tail w : ColourPath) (ss : List (Seed Vertex)) :
    w∈DLDS.Flow.SeedFirstProduction.words e z tail ss ↔
      (w=tail ∧ (e=false ∨ z=false ∨ tail≠[] ∨ ss=[])) ∨
      (z=true ∧ tail=[] ∧ w∈ss.map Seed.word) := by
  cases e <;> cases z <;> cases tail <;> cases ss <;>
    simp [DLDS.Flow.SeedFirstProduction.words,continuations] <;> tauto

theorem empty_word_iff (e z : Bool) (tail : ColourPath) (ss : List (Seed Vertex)) :
    []∈DLDS.Flow.SeedFirstProduction.words e z tail ss ↔
      tail=[] ∧ (e=false ∨ z=false ∨ ss=[] ∨ []∈ss.map Seed.word) := by
  rw [word_mem_iff]
  cases e <;> cases z <;> cases tail <;> simp <;> tauto

/-- Adding seeds can remove an empty ordinary continuation. It cannot
remove a nonempty admitted word when the seed-word language grows. -/
theorem nonempty_seed_extension (e z : Bool) (tail w : ColourPath)
    (ss tt : List (Seed Vertex)) (sub : ss.map Seed.word ⊆ tt.map Seed.word)
    (nonempty : w≠[]) (prior : w∈DLDS.Flow.SeedFirstProduction.words e z tail ss) :
    w∈DLDS.Flow.SeedFirstProduction.words e z tail tt := by
  rw [word_mem_iff] at prior ⊢
  rcases prior with ⟨rfl,_⟩|⟨hz,ht,hw⟩
  · exact Or.inl ⟨rfl,Or.inr (Or.inr (Or.inl nonempty))⟩
  · exact Or.inr ⟨hz,ht,sub hw⟩

theorem ordinary_nonempty_input (z : Bool) (tail : ColourPath) (ss : List (Seed Vertex)) :
    tail∈DLDS.Flow.SeedFirstProduction.words false z tail ss :=
  (word_mem_iff _ _ _ _ _).mpr (Or.inl ⟨rfl,Or.inl rfl⟩)


theorem updated_seed_loss_iff (ss tt : List (Seed Vertex))
    (included : ss.map Seed.word ⊆ tt.map Seed.word) (e z : Bool) (tail w : ColourPath)
    (prior : w∈DLDS.Flow.SeedFirstProduction.words e z tail ss) :
    w∉DLDS.Flow.SeedFirstProduction.words e z tail tt ↔
      e=true ∧ z=true ∧ tail=[] ∧ w=[] ∧ ss=[] ∧ tt≠[] ∧ []∉tt.map Seed.word := by
  constructor
  · intro lost
    have wordEmpty : w=[] := by
      by_contra nonempty
      exact lost (nonempty_seed_extension e z tail w ss tt included nonempty prior)
    subst w
    have before := (empty_word_iff e z tail ss).mp prior
    rcases before with ⟨tailEmpty,cause⟩
    subst tail
    have forbidden : ¬(e=false ∨ z=false ∨ tt=[] ∨ []∈tt.map Seed.word) := by
      intro alternative
      exact lost ((empty_word_iff e z [] tt).mpr ⟨rfl,alternative⟩)
    have et : e=true := by cases e <;> simp_all
    have zt : z=true := by cases z <;> simp_all
    have nonempty : tt≠[] := by intro eq; exact forbidden (Or.inr (Or.inr (Or.inl eq)))
    have noEmpty : []∉tt.map Seed.word := by intro h; exact forbidden (Or.inr (Or.inr (Or.inr h)))
    have priorNil : ss=[] := by
      rcases cause with h|h|h|h
      · simp [et] at h
      · simp [zt] at h
      · exact h
      · exact False.elim (noEmpty (included h))
    exact ⟨et,zt,rfl,rfl,priorNil,nonempty,noEmpty⟩
  · rintro ⟨rfl,rfl,rfl,rfl,rfl,nonempty,noEmpty⟩
    intro member
    have alternatives := (empty_word_iff true true [] tt).mp member
    simpa [nonempty,noEmpty] using alternatives

end DLDS.Compression.Ancestry.Uniform
