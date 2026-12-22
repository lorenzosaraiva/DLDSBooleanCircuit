import DLDS.Compression.Rules.Fusion
import DLDS.Flow.OccurrenceCover.Leaf.AncestryZeroContractionState

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
namespace DLDS.Compression.JointRecolour

def edgeMap (selected : Deduction) (e : Deduction) : Deduction :=
  if e == selected then edge e.START e.END 0 [] else e

/-- Follows all deduction walks from the source to the target with the given colour word and returns their words after applying the selected edge recolouring. -/
def images (d : Graph) (selected : Deduction) : Vertex → ColourPath → Vertex → List ColourPath
  | x, [], target => if x == target then [[]] else []
  | x, c::rest, target =>
      (d.EDGES.filter fun e => e.START == x && e.COLOUR == c).flatMap fun e =>
        (images d selected e.END rest target).map fun tail => (edgeMap selected e).COLOUR::tail

def records (d : Graph) (selected : Deduction) : List Ancestral :=
  d.PATHS.flatMap fun a => (images d selected a.END a.COLOURS a.START).map
    fun word => path a.START a.END word

def supportedB (d : Graph) (selected : Deduction) : Bool :=
  d.PATHS.all fun a => !(images d selected a.END a.COLOURS a.START).isEmpty

def graph (d : Graph) (selected : Deduction) : Graph :=
  dlds d.NODES ((d.EDGES.map (edgeMap selected)).eraseDups) ((records d selected).eraseDups)

def useMap (selected : Deduction) (v : Vertex) (u : Use Vertex) : Use Vertex :=
  if u.edge id v == selected then ⟨u.port,0,[]⟩ else u

def production (d : Graph) (selected : Deduction) (e : Vertex × Production) : Production :=
  let seeds := addresses d e.1
  match e.2 with
  | .hyp _ => .hyp (.plain::seeds)
  | .intro a u _ => .intro a (useMap selected e.1 u) seeds
  | .elim m n _ => .elim (useMap selected e.1 m) (useMap selected e.1 n) seeds

def apply (s : State) (selected : Deduction) : State :=
  let d := graph s.graph selected
  ⟨d,s.productionList.map fun e => (e.1,production d selected e)⟩

@[simp] theorem edgeMap_start (s e : Deduction) : (edgeMap s e).START=e.START := by
  simp only [edgeMap]; split <;> rfl
@[simp] theorem edgeMap_end (s e : Deduction) : (edgeMap s e).END=e.END := by
  simp only [edgeMap]; split <;> rfl

theorem image_length (d : Graph) (selected : Deduction) (x : Vertex)
    (word : ColourPath) (target : Vertex) (out : ColourPath)
    (member : out ∈ images d selected x word target) : out.length=word.length := by
  induction word generalizing x out with
  | nil =>
      simp only [images] at member
      split at member
      · simpa using List.mem_singleton.mp member
      · contradiction
  | cons c rest ih =>
      simp only [images,List.mem_flatMap,List.mem_map] at member
      obtain ⟨e,_,tail,ht,rfl⟩ := member
      simp [ih e.END tail ht]

theorem image_walk (d : Graph) (selected : Deduction) (x : Vertex)
    (word : ColourPath) (target : Vertex) (out : ColourPath)
    (member : out ∈ images d selected x word target) :
    DLDS.Flow.AuthorizedColourWalk.Walk (graph d selected) x out target := by
  induction word generalizing x out with
  | nil =>
      simp only [images] at member
      split at member
      · rename_i h
        have eq : x=target := by simpa using h
        cases List.mem_singleton.mp member
        subst x
        exact .nil _
      · contradiction
  | cons c rest ih =>
      simp only [images,List.mem_flatMap,List.mem_map,List.mem_filter] at member
      obtain ⟨e,⟨he,h⟩,tail,ht,rfl⟩ := member
      have start : e.START=x := by
        simp only [Bool.and_eq_true,beq_iff_eq] at h
        exact h.1
      have mapped : edgeMap selected e ∈ (graph d selected).EDGES := by
        simp only [graph,List.mem_eraseDups,List.mem_map]
        exact ⟨e,he,rfl⟩
      have result := DLDS.Flow.AuthorizedColourWalk.Walk.cons mapped (by simpa using ih e.END tail ht)
      simpa [start] using result

theorem walk_has_image (d : Graph) (selected : Deduction) {x : Vertex}
    {word : ColourPath} {target : Vertex} (walk : DLDS.Flow.AuthorizedColourWalk.Walk d x word target) :
    ∃ out, out ∈ images d selected x word target := by
  induction walk with
  | nil => exact ⟨[],by simp [images]⟩
  | @cons e word target he walk ih =>
      obtain ⟨out,ho⟩ := ih
      refine ⟨(edgeMap selected e).COLOUR::out,?_⟩
      simp only [images,List.mem_flatMap,List.mem_map,List.mem_filter]
      exact ⟨e,⟨he,by simp⟩,out,ho,rfl⟩


end DLDS.Compression.JointRecolour
