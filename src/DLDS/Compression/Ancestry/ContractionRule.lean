import DLDS.Compression.Ancestry.Transport
import DLDS.Compression.SharingFamily.FamilyStructure.PreservationRule

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Flow.AuthorizedColourWalk
namespace DLDS.Compression.Ancestry

/-- Same movement policy as the contraction rule: extended arrivals are kept; hypothesis arrivals stay at their source; derived arrivals move to their premises. Every colour is read from the transported full deduction. -/
def side (d : Graph) (f : Vertex → Vertex) (change : Deduction → Deduction)
    (x : Vertex) (kind : DLDS.Compression.Contraction.Kind) : List Ancestral :=
  if kind==.extended then [] else
  let prior := _root_.DLDS.Compression.MixedEliminationContraction.arriving d x
  if kind==.hypothesis then prior.flatMap (carry d change f) else
  if prior.isEmpty then
    (_root_.DLDS.Compression.MixedEliminationContraction.incoming d x).flatMap fun e =>
      (_root_.DLDS.Compression.MixedEliminationContraction.outgoing d x).map fun out =>
        path (f out.END) (f e.START) [(change e).COLOUR,(change out).COLOUR]
  else prior.flatMap fun a => (_root_.DLDS.Compression.MixedEliminationContraction.incoming d x).flatMap fun e =>
    (words d change a).map fun w => path (f a.START) (f e.START) ((change e).COLOUR::w)

def records (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) : List Ancestral :=
  let f := location u v
  let change := transportDeduction u v p
  ((d.PATHS.filter fun a => a.END != v && (p.leftKind==.extended || a.END != u)).flatMap (carry d change f)) ++
    side d f change u p.leftKind ++ side d f change v p.rightKind

def deductionGraph (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) : Graph :=
  let prior := DLDS.Compression.Contraction.rewrite d u v p
  dlds prior.NODES prior.EDGES (records d u v p).eraseDups

def deduction (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) : State :=
  let d := deductionGraph s.graph u v p
  ⟨d,s.productionList.map fun e => (location u v e.1,transportProduction d u v p e)⟩

theorem deduction_nodes (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) :
    (deduction s u v p).graph.NODES=(DLDS.Compression.Fusion.applyPlan s u v p).graph.NODES := rfl

theorem deduction_mapping (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan d u v=.ok p) :
    EdgeMap d (deductionGraph d u v p) (location u v) (transportDeduction u v p) := by
  refine ⟨?_,?_,?_⟩
  · exact DLDS.Compression.SharingFamily.Preservation.mapped_edge d u v p matched
  · intro e; rfl
  · intro e; rfl

theorem side_sound {d target f change} (mapping : EdgeMap d target f change)
    (before : Realized d) (x : Vertex) (kind : DLDS.Compression.Contraction.Kind)
    (b : Ancestral) (member : b∈side d f change x kind) : Walk target b.END b.COLOURS b.START := by
  simp only [side] at member
  split at member
  · contradiction
  · split at member
    · obtain ⟨a,ha,hb⟩ := List.mem_flatMap.mp member
      exact carry_sound mapping (before a (List.mem_filter.mp ha).1) b hb
    · split at member
      · simp only [List.mem_flatMap,List.mem_map] at member
        obtain ⟨e,he,out,ho,rfl⟩ := member
        have ein := List.mem_filter.mp he
        have outin := List.mem_filter.mp ho
        have ee : e.END=x := by simpa using ein.2
        have os : out.START=x := by simpa using outin.2
        have tail : Walk target (f x) [(change out).COLOUR] (f out.END) := by
          have w := Walk.cons (mapping.member out outin.1) (Walk.nil (change out).END)
          simpa only [mapping.start,mapping.finish,os] using w
        have w := Walk.cons (mapping.member e ein.1) (by simpa only [mapping.finish,ee] using tail)
        simpa only [mapping.start] using w
      · simp only [List.mem_flatMap,List.mem_map] at member
        obtain ⟨a,ha,e,he,w,hw,rfl⟩ := member
        have hin := List.mem_filter.mp ha
        have ein := List.mem_filter.mp he
        have ae : a.END=x := by simpa using hin.2
        have ee : e.END=x := by simpa using ein.2
        rw [words_eq (before a hin.1)] at hw
        have tail := image_walk mapping a.END a.COLOURS a.START w hw
        have result := Walk.cons (mapping.member e ein.1) (by simpa only [mapping.finish,ee,ae] using tail)
        simpa only [mapping.start] using result

theorem deduction_realized (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (before : Realized s.graph) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) :
    Realized (deduction s u v p).graph := by
  have mapping := deduction_mapping s.graph u v p matched
  intro b hb
  simp only [deduction,deductionGraph,List.mem_eraseDups,records,List.mem_append] at hb
  rcases hb with (kept|left)|right
  · obtain ⟨a,ha,hb⟩ := List.mem_flatMap.mp kept
    exact carry_sound mapping (before a (List.mem_filter.mp ha).1) b hb
  · exact side_sound mapping before u p.leftKind b left
  · exact side_sound mapping before v p.rightKind b right


end DLDS.Compression.Ancestry
