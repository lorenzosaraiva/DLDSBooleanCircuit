import DLDS.Compression.Rules.JointRecolour

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
open DLDS.Flow.AuthorizedColourWalk
namespace DLDS.Compression.SharingFamily.WalkImages

/-- Existence of an image already requires a walk in the input graph. -/
theorem image_source (d : Graph) (selected : Deduction) (x : Vertex)
    (word : ColourPath) (target : Vertex) (out : ColourPath)
    (member : out∈DLDS.Compression.JointRecolour.images d selected x word target) : Walk d x word target := by
  induction word generalizing x out with
  | nil =>
    simp only [DLDS.Compression.JointRecolour.images] at member
    split at member
    · rename_i same
      have eq : x=target := by simpa using same
      subst x
      exact .nil _
    · contradiction
  | cons c rest ih =>
    simp only [DLDS.Compression.JointRecolour.images,List.mem_flatMap,List.mem_map,List.mem_filter] at member
    obtain ⟨e,⟨he,h⟩,tail,ht,rfl⟩ := member
    simp only [Bool.and_eq_true,beq_iff_eq] at h
    simpa only [h.1,h.2] using Walk.cons he (ih e.END tail ht)

theorem images_nonempty_iff (d : Graph) (selected : Deduction) (x : Vertex)
    (word : ColourPath) (target : Vertex) :
    DLDS.Compression.JointRecolour.images d selected x word target≠[] ↔ Walk d x word target := by
  constructor
  · intro h
    obtain ⟨out,member⟩ := List.exists_mem_of_ne_nil _ h
    exact image_source d selected x word target out member
  · intro h
    obtain ⟨out,member⟩ := DLDS.Compression.JointRecolour.walk_has_image d selected h
    exact List.ne_nil_of_mem member

/-- This guard tests all original ancestral words; its truth is independent
of the deduction chosen for recolouring. -/
theorem supported_iff (d : Graph) (selected : Deduction) :
    DLDS.Compression.JointRecolour.supportedB d selected=true ↔
      ∀ a∈d.PATHS, Walk d a.END a.COLOURS a.START := by
  simp only [DLDS.Compression.JointRecolour.supportedB,List.all_eq_true,Bool.not_eq_true',List.isEmpty_eq_false_iff]
  exact forall_congr' (fun a => forall_congr' (fun _ => images_nonempty_iff d selected a.END a.COLOURS a.START))


theorem walk_cons_view {d x word target} (walk : Walk d x word target)
    {c rest} (shape : word=c::rest) :
    ∃ e∈d.EDGES, e.START=x ∧ e.COLOUR=c ∧ Walk d e.END rest target := by
  cases walk with
  | nil => simp at shape
  | @cons e tail target he walk =>
    have eq := List.cons.inj shape
    exact ⟨e,he,rfl,eq.1,eq.2 ▸ walk⟩


end DLDS.Compression.SharingFamily.WalkImages
