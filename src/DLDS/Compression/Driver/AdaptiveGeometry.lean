import DLDS.Compression.Driver.ContractionActions

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion
namespace DLDS.Compression.Adaptive

theorem pair_sound (xs : List Vertex) (u v : Vertex) (member : (u,v) ∈ pairs xs) :
    u ∈ xs ∧ v ∈ xs ∧ u≠v ∧ u.LEVEL=v.LEVEL ∧ u.FORMULA=v.FORMULA := by
  induction xs with
  | nil => simp [pairs] at member
  | cons x xs ih =>
    simp only [pairs,List.mem_append,List.mem_map,List.mem_filter] at member
    rcases member with ⟨w,⟨hw,hp⟩,eq⟩ | tail
    · cases eq
      simp only [Bool.and_eq_true,bne_iff_ne,beq_iff_eq] at hp
      exact ⟨by simp,by simp [hw],hp.1.1,hp.1.2,hp.2⟩
    · obtain ⟨hu,hv,ne,lev,form⟩ := ih tail
      exact ⟨by simp [hu],by simp [hv],ne,lev,form⟩

theorem collision_pair (xs : List Vertex) (u v : Vertex) (hu : u ∈ xs) (hv : v ∈ xs)
    (ne : u≠v) (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA) :
    (u,v) ∈ pairs xs ∨ (v,u) ∈ pairs xs := by
  induction xs with
  | nil => cases hu
  | cons x xs ih =>
    rcases List.mem_cons.mp hu with rfl | hu
    · have hv' : v ∈ xs := by simpa [Ne.symm ne] using hv
      left
      simp [pairs,hv',ne,lev,form]
    · have tailU : u ∈ xs := hu
      rcases List.mem_cons.mp hv with rfl | hv
      · right
        simp [pairs,tailU,Ne.symm ne,lev.symm,form.symm]
      · rcases ih hu hv with h | h
        · exact Or.inl (List.mem_append_right _ h)
        · exact Or.inr (List.mem_append_right _ h)

theorem normal_iff (d : Graph) : Normal d ↔
    ∀ u ∈ d.NODES, ∀ v ∈ d.NODES, u.LEVEL=v.LEVEL → u.FORMULA=v.FORMULA → u=v := by
  constructor
  · intro normal u hu v hv lev form
    by_contra ne
    rcases collision_pair _ u v hu hv ne lev form with h | h <;> rw [normal] at h <;> cases h
  · intro unique
    apply List.eq_nil_iff_forall_not_mem.mpr
    rintro ⟨u,v⟩ member
    obtain ⟨hu,hv,ne,lev,form⟩ := pair_sound _ u v member
    exact ne (unique u hu v hv lev form)


theorem mde_match_decreases (s : State) (u v : Vertex) (tag : DLDS.Compression.MdeTranscription.Rule) (d : Graph)
    (listed : v ∈ s.graph.NODES) (found : DLDS.Compression.MixedEliminationContraction.applyPair s.graph u v=some (tag,d)) :
    d.NODES.length < s.graph.NODES.length := by
  unfold DLDS.Compression.MixedEliminationContraction.applyPair at found
  repeat' first | split at found | contradiction
  all_goals
    simp only [Option.some.injEq,Prod.mk.injEq] at found
    rw [← found.2]
    exact mde_decreases s u v _ _ listed

end DLDS.Compression.Adaptive
