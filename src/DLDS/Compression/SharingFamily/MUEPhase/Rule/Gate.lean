import DLDS.Compression.SharingFamily.MUEPhase.Separate.Simulation

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_deduction_separate_reading {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (rest : List (Vertex×Vertex)) (head : pending .mue s.graph=(u,v)::rest)
    (p : DLDS.Compression.Contraction.Plan) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (separate : p.edgeCase=false) :
    ∀fuel,DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel (DLDS.Compression.SharingFamily.Prefix.originalRoot k) ⊆
      DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
        (stdFuel (deduction s u v p).graph) (DLDS.Compression.SharingFamily.Prefix.originalRoot k) := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have supported := mue_matched_supported trace u v member p matched
  have nextEq : next .mue s u v=some (p.ruleName++"+ancestry-paths",deduction s u v p) := by simp [next,matched,supported]
  obtain ⟨a,actionEq,stateEq⟩ := action_exists_of_next .mue s u v pair.2.1 _ _ nextEq
  have child : Frame k (deduction s u v p) := stateEq ▸ action_frame frame head a actionEq
  have positive := pending_positive frame member
  have rootU : DLDS.Compression.SharingFamily.Prefix.originalRoot k≠u := by
    intro eq; have lev := congrArg Vertex.LEVEL eq; rw [DLDS.Compression.SharingFamily.Prefix.root_level] at lev; omega
  have rootV : DLDS.Compression.SharingFamily.Prefix.originalRoot k≠v := by
    intro eq; have lev := congrArg Vertex.LEVEL eq; rw [DLDS.Compression.SharingFamily.Prefix.root_level] at lev; omega
  have away : ¬FreshSide u v (DLDS.Compression.SharingFamily.Prefix.originalRoot k) := by
    rintro ⟨h|h,_⟩
    · exact rootU h
    · exact rootV h
  have outside : InputsAway s u v (DLDS.Compression.SharingFamily.Prefix.originalRoot k) := by
    intro y hy e he eq
    have edge : e∈s.graph.EDGES ∧ e.END=y := by simpa [_root_.DLDS.Compression.MixedEliminationContraction.incoming] using he
    have level := frame.levels e edge.1
    rw [eq,DLDS.Compression.SharingFamily.Prefix.root_level] at level
    omega
  intro fuel r hr
  obtain ⟨out,ho,variant⟩ := mue_separate_deduction_routes trace head p matched separate child
    fuel (DLDS.Compression.SharingFamily.Prefix.originalRoot k) frame.root.1 outside r hr
  have same := deduction_variant_away variant away
  rw [same,DLDS.Compression.SimpleFusion.endpoint_other u v (DLDS.Compression.SharingFamily.Prefix.originalRoot k) rootU rootV] at ho
  exact ho

theorem mue_deduction_separate_gate {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (rest : List (Vertex×Vertex)) (head : pending .mue s.graph=(u,v)::rest)
    (p : DLDS.Compression.Contraction.Plan) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (separate : p.edgeCase=false) (parent : sharedGate s=true) :
    ∃a,action .mue s u v=some a ∧ a.next=deduction s u v p ∧ sharedGate a.next=true := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have supported := mue_matched_supported trace u v member p matched
  have nextEq : next .mue s u v=some (p.ruleName++"+ancestry-paths",deduction s u v p) := by simp [next,matched,supported]
  obtain ⟨a,actionEq,stateEq⟩ := action_exists_of_next .mue s u v pair.2.1 _ _ nextEq
  have child : Frame k (deduction s u v p) := stateEq ▸ action_frame frame head a actionEq
  obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ (frame.gate_iff_live.mp parent)
  have moved := mue_deduction_separate_reading trace u v rest head p matched separate (stdFuel s.graph) hr
  refine ⟨a,actionEq,stateEq,?_⟩
  rw [stateEq]
  exact child.gate_iff_live.mpr (List.ne_nil_of_mem moved)

end DLDS.Compression.Ancestry.AncestrySchedule
