import DLDS.Compression.Rules.FanCone
import DLDS.Compression.Rules.FanGraph

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
namespace DLDS.Compression.Ancestry.Uniform

def properCone (s : State) (v : Vertex) : List Vertex :=
  (DLDS.Compression.Fan.cone s.graph s.graph.NODES.length v).filter fun x => v.LEVEL<x.LEVEL

theorem proper_cone_member {s v x} (hx : x∈properCone s v) :
    x∈DLDS.Compression.Fan.cone s.graph s.graph.NODES.length v ∧ v.LEVEL<x.LEVEL := by
  simpa [properCone] using hx

theorem proper_cone_input (s : State) (v : Vertex) (levels : _root_.DLDS.Flow.UnitLevels s.graph)
    (clean : DLDS.Compression.Fan.pureConeB s v=true) (x : Vertex)
    (inside : x∈DLDS.Compression.Fan.cone s.graph s.graph.NODES.length v) (above : v.LEVEL≤x.LEVEL)
    (q : Production) (selected : Selected s.productionList s.graph x q) (input : Use Vertex)
    (member : input∈q.inputs) : input.port∈properCone s v := by
  have auth := selected.2
  simp only [authorizedB,Bool.and_eq_true] at auth
  have incoming := of_decide_eq_true (List.all_eq_true.mp auth.1.2 input member)
  have edge := mem_incoming_mem_edges x s.graph incoming
  have lev := levels _ edge
  apply List.mem_filter.mpr
  refine ⟨DLDS.Compression.Fan.pureCone_closed s v clean _ edge inside,?_⟩
  change decide (v.LEVEL < input.port.LEVEL)=true
  apply decide_eq_true
  change input.port.LEVEL=x.LEVEL+1 at lev
  omega

theorem proper_cone_no_record (s : State) (v : Vertex) (clean : DLDS.Compression.Fan.pureConeB s v=true)
    (x : Vertex) (hx : x∈properCone s v) (a : Ancestral) (ha : a∈s.graph.PATHS) : a.END≠x := by
  intro eq
  have facts := proper_cone_member hx
  simp only [DLDS.Compression.Fan.pureConeB,Bool.and_eq_true] at clean
  have this := List.all_eq_true.mp clean.2 a ha
  have ne : x≠v := by intro e; rw [e] at facts; omega
  simpa [eq,facts.1,ne] using this

theorem location_above (u v x : Vertex) (same : u.LEVEL=v.LEVEL) (above : v.LEVEL<x.LEVEL) :
    location u v x=x := by
  have xu : x≠u := by intro eq; rw [eq] at above; omega
  have xv : x≠v := by intro eq; rw [eq] at above; omega
  simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,xu,xv]

theorem location_preimage_above (u v x y : Vertex) (same : u.LEVEL=v.LEVEL)
    (above : v.LEVEL<x.LEVEL) (eq : location u v y=x) : y=x := by
  have level := DLDS.Compression.Fan.location_level u v same y
  rw [eq] at level
  rw [location_above u v y same (by omega)] at eq
  exact eq


theorem addresses_nil_of_no_record (d : Graph) (x : Vertex)
    (absent : ∀ a∈d.PATHS,a.END≠x) : addresses d x=[] := by
  have empty : (d.PATHS.filter fun a=>a.END==x)=[] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro a ha
    have pair := List.mem_filter.mp ha
    exact absent a pair.1 (by simpa using pair.2)
  simp [addresses,empty]


end DLDS.Compression.Ancestry.Uniform

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
namespace DLDS.Compression.Ancestry.Uniform


theorem common_source (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (common : Deduction) (member : common∈p.common) :
    common.START=u := by
  have frame := DLDS.Compression.Fan.plan_presentation s u v p matched
  rw [frame.groups] at member
  have prior := (List.mem_filter.mp member).1
  rw [frame.prior] at prior
  exact ((DLDS.Compression.Fan.outgoing_member _ _ _).mp prior).2


end DLDS.Compression.Ancestry.Uniform

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
namespace DLDS.Compression.Ancestry.Uniform

theorem common_geometry (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (common : Deduction) (rest : List Deduction)
    (head : p.common=common::rest) :
    let e := _root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common
    e∈(DLDS.Compression.Fan.applyPlan s u v p).graph.EDGES ∧
    e=edge (location u v v) (location u v p.freshUse.END) p.channel p.label := by
  have frame := DLDS.Compression.Fan.plan_presentation s u v p matched
  have member : common∈p.common := by simp [head]
  have group := member
  rw [frame.groups] at group
  have prior := (List.mem_filter.mp group).1
  have target : common.END=p.freshUse.END := by simpa using (List.mem_filter.mp group).2
  have source := common_source s u v p matched common member
  have channel : p.channel=common.COLOUR := by simpa [head] using frame.channel
  have label : p.label=common.DEPENDENCY := by simpa [head] using frame.label
  constructor
  · simp only [DLDS.Compression.Fan.applyPlan,DLDS.Compression.Fan.graph,List.mem_eraseDups,List.mem_map]
    refine ⟨common,List.mem_append.mpr (Or.inr ?_),rfl⟩
    simp [DLDS.Compression.Fan.outgoing,prior]
  · change edge (location u v common.START) (location u v common.END) common.COLOUR common.DEPENDENCY=_
    rw [source,target,DLDS.Compression.Fan.location_same,channel,label]


end DLDS.Compression.Ancestry.Uniform

end
