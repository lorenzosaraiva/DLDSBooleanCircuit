import DLDS.Compression.SharingFamily.Uniform.Coverage.SourceMaps
import DLDS.Compression.SharingFamily.Uniform.Frame

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

set_option maxHeartbeats 1000000 in
theorem fan_arrival_heads (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) :
    ∀a∈_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph v,a.COLOURS.head?=some 0 := by
  unfold DLDS.Compression.Fan.plan at matched
  repeat' first | contradiction | split at matched | dsimp at matched
  all_goals cases matched; simp_all

theorem head_zero_cons (w : ColourPath) (head : w.head?=some 0) : 0::w.tail=w := by
  cases w with
  | nil => contradiction
  | cons c rest =>
    have eq : c=0 := by simpa using head
    simp [eq]

theorem zero_fan_records (d : Graph) (v : Vertex) (p : DLDS.Compression.Fan.Plan) (zero : p.channel=0)
    (heads : ∀a∈_root_.DLDS.Compression.MixedEliminationContraction.arriving d v,a.COLOURS.head?=some 0) (a : Ancestral) :
    a∈DLDS.Compression.Fan.records d v p ↔ a∈d.PATHS ∨ a=path p.freshUse.END v [0] := by
  have moved (prior : Ancestral) (member : prior∈_root_.DLDS.Compression.MixedEliminationContraction.arriving d v) :
      path prior.START v (p.channel::prior.COLOURS.tail)=prior := by
    have endpoint : prior.END=v := by simpa using (List.mem_filter.mp member).2
    rw [zero,head_zero_cons prior.COLOURS (heads prior member),←endpoint]
  constructor
  · intro member
    simp only [DLDS.Compression.Fan.records,List.mem_append,List.mem_singleton] at member
    rcases member with (kept|mapped)|updated
    · exact Or.inl (List.mem_filter.mp kept).1
    · obtain ⟨prior,ho,eq⟩ := List.mem_map.mp mapped
      exact Or.inl ((moved prior ho).symm.trans eq ▸ (List.mem_filter.mp ho).1)
    · exact Or.inr (by simpa [zero] using updated)
  · rintro (prior|rfl)
    · by_cases endpoint : a.END=v
      · have member : a∈_root_.DLDS.Compression.MixedEliminationContraction.arriving d v := List.mem_filter.mpr ⟨prior,by simp [endpoint]⟩
        exact List.mem_append.mpr (Or.inl (List.mem_append.mpr (Or.inr (List.mem_map.mpr ⟨a,member,moved a member⟩))))
      · exact List.mem_append.mpr (Or.inl (List.mem_append.mpr (Or.inl (List.mem_filter.mpr ⟨prior,by simp [endpoint]⟩))))
    · simp [DLDS.Compression.Fan.records,zero]

theorem zero_fan_record_kept (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan) (zero : p.channel=0)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (a : Ancestral) (member : a∈s.graph.PATHS) :
    DLDS.Compression.Contraction.mapAncestor u v (DLDS.Compression.Contraction.replacement u v) a∈(DLDS.Compression.Fan.graph s.graph u v p).PATHS := by
  apply List.mem_eraseDups.mpr
  exact List.mem_map.mpr ⟨a,(zero_fan_records _ _ _ zero (fan_arrival_heads s u v p matched) a).mpr (Or.inl member),rfl⟩

theorem zero_fan_record_preimage (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan) (zero : p.channel=0)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (a : Ancestral) (member : a∈(DLDS.Compression.Fan.graph s.graph u v p).PATHS) :
    (∃prior∈s.graph.PATHS,DLDS.Compression.Contraction.mapAncestor u v (DLDS.Compression.Contraction.replacement u v) prior=a) ∨
    a=path (location u v p.freshUse.END) (location u v v) [0] := by
  obtain ⟨prior,ho,eq⟩ := List.mem_map.mp (List.mem_eraseDups.mp member)
  rcases (zero_fan_records _ _ _ zero (fan_arrival_heads s u v p matched) prior).mp ho with kept|updated
  · exact Or.inl ⟨prior,kept,eq⟩
  · subst prior; exact Or.inr eq.symm

theorem zero_fan_seed_extension (s : State) (u v x : Vertex) (p : DLDS.Compression.Fan.Plan)
    (zero : p.channel=0) (matched : DLDS.Compression.Fan.plan s u v=.ok p) :
    (addresses s.graph x).map Seed.word ⊆ (addresses (DLDS.Compression.Fan.graph s.graph u v p) (location u v x)).map Seed.word := by
  intro w hw
  obtain ⟨a,ha,endpoint,word⟩ := (address_word_iff _ _ _).mp hw
  exact (address_word_iff _ _ _).mpr ⟨_,zero_fan_record_kept s u v p zero matched a ha,by change location u v a.END=location u v x; rw [endpoint],word⟩

theorem zero_fan_words_away {k} (s : State) (u v x : Vertex) (p : DLDS.Compression.Fan.Plan)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (hx : x∈s.graph.NODES)
    (different : u≠v) (same : u.FORMULA=v.FORMULA) (xu : x≠u) (xv : x≠v)
    (zero : p.channel=0) (matched : DLDS.Compression.Fan.plan s u v=.ok p) (w : ColourPath) :
    w∈(addresses s.graph x).map Seed.word ↔
      w∈(addresses (DLDS.Compression.Fan.graph s.graph u v p) (location u v x)).map Seed.word := by
  constructor
  · intro hw; exact zero_fan_seed_extension s u v x p zero matched hw
  · intro hw
    obtain ⟨a,ha,endpoint,word⟩ := (address_word_iff _ _ _).mp hw
    have fresh := DLDS.Compression.ContractionAlgebra.replacement_not_prior s.graph u v frame.numbers hu
    have fixed := DLDS.Compression.SimpleFusion.endpoint_other u v x xu xv
    have ne : location u v x≠DLDS.Compression.Contraction.replacement u v := by rw [fixed]; intro eq; exact fresh (eq ▸ hx)
    have mapping := fan_collapse s u v p different same matched
    rcases zero_fan_record_preimage s u v p zero matched a ha with ⟨prior,ho,rfl⟩|updated
    · have ending : location u v prior.END=location u v x := endpoint
      have endEq : prior.END=x := (mapping.fixed (by simpa [ending] using ne)).symm.trans (ending.trans fixed)
      exact (address_word_iff _ _ _).mpr ⟨prior,ho,endEq,word⟩
    · rw [updated] at endpoint
      change location u v v=location u v x at endpoint
      exact False.elim (ne (endpoint.symm.trans mapping.right))

theorem zero_fan_seed (s : State) (u v x : Vertex) (p : DLDS.Compression.Fan.Plan) (zero : p.channel=0)
    (chosen : x=u ∨ x=v) : [0]∈(addresses (DLDS.Compression.Fan.graph s.graph u v p) (location u v x)).map Seed.word := by
  have member := DLDS.Compression.Fan.record_empty_seed s.graph u v p
  have words : [p.channel]∈(addresses (DLDS.Compression.Fan.graph s.graph u v p) (location u v v)).map Seed.word :=
    List.mem_map.mpr ⟨_,member,rfl⟩
  rcases chosen with rfl|rfl
  · simpa [zero,location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint] using words
  · simpa only [Seed.word,zero] using words

end DLDS.Compression.Ancestry.Uniform
