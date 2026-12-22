import DLDS.Compression.SharingFamily.MUEPhase.Joint.Gate
import DLDS.Compression.SharingFamily.MUEPhase.Rule.Gate
import DLDS.Compression.SharingFamily.MUEPhase.Rule.Simulation
import DLDS.Compression.SharingFamily.Uniform.FailureStep

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_deduction_gate {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (parent : sharedGate s=true) :
    ∃a,action .mue s u v=some a ∧ a.next=deduction s u v p ∧ sharedGate a.next=true := by
  cases common : p.edgeCase with
  | true => exact mue_deduction_common_gate trace u v rest head p matched common parent
  | false => exact mue_deduction_separate_gate trace u v rest head p matched common parent

theorem mue_action_gate {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action .mue s u v=some a) (parent : sharedGate s=true) : sharedGate a.next=true := by
  cases matched : DLDS.Compression.Contraction.plan s.graph u v with
  | ok p =>
    obtain ⟨b,hb,_,gate⟩ := mue_deduction_gate trace head p matched parent
    have eq : b=a := Option.some.inj (hb.symm.trans chosen)
    simpa only [eq] using gate
  | error message =>
    cases jointEq : joint s u v with
    | none => simp [action,next,matched,jointEq] at chosen
    | some z =>
      obtain ⟨b,hb,state,gate⟩ := mue_joint_gate trace u v rest head message matched z jointEq parent
      have eq : b=a := Option.some.inj (hb.symm.trans chosen)
      simpa only [←state,eq] using gate

theorem mue_trace_ready {k s z} (trace : Trace .mue s z) (past : Trace .mue (initial k) s)
    (ready : sharedGate s=true) : sharedGate z=true := by
  induction trace with
  | refl => exact ready
  | @step s z u v rest a head chosen tail ih =>
    exact ih (past.transitive (.step head chosen (.refl _))) (mue_action_gate past head a chosen ready)

theorem mue_every_prefix_ready {k s} (trace : Trace .mue (initial k) s) : sharedGate s=true :=
  mue_trace_ready trace (.refl _) (initial_ready k)

theorem mue_ne_semantic_failure (k : Nat) : (runPhase .mue (initial k)).status≠.semanticFailure := by
  intro failed
  obtain ⟨s,u,v,rest,a,trace,ready,head,chosen,bad,_⟩ := phase_failure_step .mue (initial k) (initial_ready k) failed
  have pass := mue_action_gate trace head a chosen ready
  rw [pass] at bad
  contradiction

theorem mue_complete (k : Nat) : (runPhase .mue (initial k)).status=.complete := by
  cases status : (runPhase .mue (initial k)).status with
  | complete => rfl
  | blocked => exact False.elim (mue_phase_ne_blocked k status)
  | semanticFailure => exact False.elim (mue_ne_semantic_failure k status)

theorem mue_output (k : Nat) :
    Trace .mue (initial k) (runPhase .mue (initial k)).state ∧
    pending .mue (runPhase .mue (initial k)).state.graph=[] ∧
    sharedGate (runPhase .mue (initial k)).state=true ∧
    DLDS.Flow.SeedFirstProduction.evaluate (runPhase .mue (initial k)).state.productionList (runPhase .mue (initial k)).state.graph
      (stdFuel (runPhase .mue (initial k)).state.graph) (DLDS.Compression.SharingFamily.Prefix.originalRoot k)≠[] := by
  have facts := phase_facts .mue (initial k)
  have ready := facts.2 (mue_complete k)
  exact ⟨facts.1,ready.1,ready.2,(trace_frame facts.1 (initial_frame k)).gate_iff_live.mp ready.2⟩


end DLDS.Compression.Ancestry.AncestrySchedule
