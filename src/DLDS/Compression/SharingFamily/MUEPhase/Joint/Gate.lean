import DLDS.Compression.SharingFamily.MUEPhase.Joint.Routes
import DLDS.Compression.SharingFamily.Uniform.Zero.RouteInclusion

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Compression.SharingFamily.Prefix (originalRoot root_level)
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_joint_reading {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (z : State) (chosen : DLDS.Compression.SharingFamily.joint s u v=some z) :
    ∀fuel,DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel (originalRoot k) ⊆
      DLDS.Flow.SeedFirstProduction.evaluate z.productionList z.graph fuel (originalRoot k) := by
  have frame := trace_frame trace (initial_frame k)
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have positive := pending_positive frame member
  have rootU : originalRoot k≠u := by intro eq; have lev := congrArg Vertex.LEVEL eq; rw [root_level] at lev; omega
  have rootV : originalRoot k≠v := by intro eq; have lev := congrArg Vertex.LEVEL eq; rw [root_level] at lev; omega
  have fixed := DLDS.Compression.SimpleFusion.endpoint_other u v (originalRoot k) rootU rootV
  have saved := chosen
  unfold DLDS.Compression.SharingFamily.joint at chosen
  cases matched : DLDS.Compression.Fan.plan s u v with
  | error message => simp [matched,Except.toOption] at chosen
  | ok p =>
    simp only [matched,Except.toOption,Bind.bind,Option.bind] at chosen
    cases hc : p.common with
    | nil => simp [hc] at chosen
    | cons common tail =>
      simp only [hc] at chosen
      split at chosen
      · contradiction
      · split at chosen
        · cases chosen
          have geo := fan_common_geometry s u v p matched common tail hc
          by_cases zero : p.channel=0
          · have raw : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES := by
              have found := member
              simp only [pending,List.mem_mergeSort,List.mem_filter] at found
              exact found.1
            have fresh := (trace_selection trace (initial_frame k) (initial_selection k).1 (initial_selection k).2).1 u v raw
            have ordinary := (mue_trace_ports trace (initial_ports k) v pair.2.1 fresh).1
              p.freshUse geo.2.2.2.2.2.1 geo.2.2.2.2.2.2
            have label := fan_label_weak k s u v p (mue_trace_labels trace (initial_labels k)) matched ordinary.2
            intro fuel
            simpa only [fixed] using zero_joint_away s u v p _ frame pair.1
              (trace_addresses trace (initial_addresses k)) zero ordinary.1 label matched saved fuel
              (originalRoot k) frame.root.1 rootU rootV
          · have channel : 0<common.COLOUR := by rw [geo.2.2.2.1] at zero; omega
            intro fuel r hr
            obtain ⟨out,ho,deps,word⟩ := mue_positive_joint_routes trace head p matched common tail hc channel
              fuel (originalRoot k) frame.root.1 r hr
            have literal : recolourWord s.graph common (originalRoot k) r.2=r.2 :=
              recolour_word_below _ _ _ (by rw [geo.2.1,root_level]; exact positive) _
            have eq : out=r := by
              apply Prod.ext (show out.1=r.1 from deps)
              rcases word with same|⟨selected,_,_⟩
              · exact same.trans literal
              · exact False.elim (selected.elim rootU rootV)
            simpa only [eq,fixed] using ho
        · contradiction

theorem mue_joint_gate {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (rest : List (Vertex×Vertex)) (head : pending .mue s.graph=(u,v)::rest)
    (message : String) (paperFailed : DLDS.Compression.Contraction.plan s.graph u v=.error message)
    (z : State) (chosen : DLDS.Compression.SharingFamily.joint s u v=some z) (parent : sharedGate s=true) :
    ∃a,action .mue s u v=some a ∧ a.next=z ∧ sharedGate z=true := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have nextEq : next .mue s u v=some ("joint-common-lambda",z) := by simp [next,paperFailed,chosen]
  obtain ⟨a,actionEq,stateEq⟩ := action_exists_of_next .mue s u v pair.2.1 _ z nextEq
  have child : Frame k z := stateEq ▸ action_frame frame head a actionEq
  obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ (frame.gate_iff_live.mp parent)
  have moved := mue_joint_reading trace head z chosen (stdFuel s.graph) hr
  have standard := child.route_at_standard (originalRoot k) child.root.1 (stdFuel s.graph) r moved
  refine ⟨a,actionEq,stateEq,child.gate_iff_live.mpr ?_⟩
  intro empty
  rw [empty] at standard
  contradiction

end DLDS.Compression.Ancestry.AncestrySchedule
