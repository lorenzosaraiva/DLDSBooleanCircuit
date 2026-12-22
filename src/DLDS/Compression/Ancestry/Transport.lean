import DLDS.Flow.OccurrenceCover.Leaf.AncestryZeroContractionState
import DLDS.Flow.Routes.RouteFlow.Model

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.AuthorizedColourWalk
namespace DLDS.Compression.Ancestry

def Realized (d : Graph) : Prop := ∀ a∈d.PATHS, Walk d a.END a.COLOURS a.START


/-- Follows all deduction walks from the source to the target with the given colour word and records the colours of the transformed edges in traversal order. -/
def images (d : Graph) (change : Deduction → Deduction) : Vertex → ColourPath → Vertex → List ColourPath
  | x,[],target => if x==target then [[]] else []
  | x,c::rest,target => (d.EDGES.filter fun e => e.START==x && e.COLOUR==c).flatMap fun e =>
      (images d change e.END rest target).map fun tail => (change e).COLOUR::tail

theorem has_image (d : Graph) (change : Deduction → Deduction) {x word target}
    (walk : Walk d x word target) : ∃ out, out∈images d change x word target := by
  induction walk with
  | nil => exact ⟨[],by simp [images]⟩
  | @cons e word target he walk ih =>
    obtain ⟨out,ho⟩ := ih
    refine ⟨(change e).COLOUR::out,?_⟩
    simp only [images,List.mem_flatMap,List.mem_filter,List.mem_map]
    exact ⟨e,⟨he,by simp⟩,out,ho,rfl⟩

structure EdgeMap (d target : Graph) (f : Vertex → Vertex) (change : Deduction → Deduction) : Prop where
  member : ∀ e∈d.EDGES, change e∈target.EDGES
  start : ∀ e, (change e).START=f e.START
  finish : ∀ e, (change e).END=f e.END

theorem image_walk {d target f change} (mapping : EdgeMap d target f change)
    (x : Vertex) (word : ColourPath) (anchor : Vertex) (out : ColourPath)
    (member : out∈images d change x word anchor) : Walk target (f x) out (f anchor) := by
  induction word generalizing x out with
  | nil =>
    simp only [images] at member
    split at member
    · rename_i h
      have eq : x=anchor := by simpa using h
      cases List.mem_singleton.mp member
      subst x
      exact .nil _
    · contradiction
  | cons c rest ih =>
    simp only [images,List.mem_flatMap,List.mem_filter,List.mem_map] at member
    obtain ⟨e,⟨he,h⟩,tail,ht,rfl⟩ := member
    have start : e.START=x := by
      simp only [Bool.and_eq_true,beq_iff_eq] at h
      exact h.1
    have result := Walk.cons (mapping.member e he) (by simpa only [mapping.finish] using ih e.END tail ht)
    simpa only [mapping.start,start] using result

/-- Returns the transported words when the image list is nonempty and otherwise retains the supplied word. -/
def words (d : Graph) (change : Deduction → Deduction) (a : Ancestral) : List ColourPath :=
  let out := images d change a.END a.COLOURS a.START
  if out.isEmpty then [a.COLOURS] else out

theorem words_eq {d change a} (walk : Walk d a.END a.COLOURS a.START) :
    words d change a=images d change a.END a.COLOURS a.START := by
  obtain ⟨out,h⟩ := has_image d change walk
  have ne := List.ne_nil_of_mem h
  simp only [words,List.isEmpty_iff,ne,ite_false]

theorem words_nonempty (d : Graph) (change : Deduction → Deduction) (a : Ancestral) :
    words d change a≠[] := by
  simp only [words]
  split
  · simp
  · rename_i h
    intro eq
    apply h
    simp [eq]

def carry (d : Graph) (change : Deduction → Deduction) (f : Vertex → Vertex)
    (a : Ancestral) : List Ancestral :=
  (words d change a).map fun w => path (f a.START) (f a.END) w

theorem carry_sound {d target f change a} (mapping : EdgeMap d target f change)
    (walk : Walk d a.END a.COLOURS a.START) (b : Ancestral) (member : b∈carry d change f a) :
    Walk target b.END b.COLOURS b.START := by
  obtain ⟨w,hw,rfl⟩ := List.mem_map.mp member
  rw [words_eq walk] at hw
  exact image_walk mapping _ _ _ _ hw


end DLDS.Compression.Ancestry
