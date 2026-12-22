import DLDS.Compression.SharingFamily.CombinedRoutesMDE

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Output

/-- The adapter reuses the priority driver's dispatcher, pending order, events and strict decrease. The gate checks a result after orientation and rewrite selection. -/

def phaseWith (test : State → Bool) (phase : Phase) (s : State) : Result :=
  if !test s then ⟨s,phase,.semanticFailure,[]⟩ else
  match pending phase s.graph with
  | [] => ⟨s,phase,.complete,[]⟩
  | (u,v)::_ => match DLDS.Compression.Ancestry.AncestrySchedule.action phase s u v with
    | none => ⟨s,phase,.blocked,[]⟩
    | some a =>
      let result := phaseWith test phase a.next
      ⟨result.state,phase,result.status,⟨phase,u.NUMBER,v.NUMBER,a.name⟩::result.events⟩
termination_by s.graph.NODES.length
decreasing_by exact a.decreases

def runWith (test : State → Bool) (s : State) : Result :=
  let first := phaseWith test .mue s
  if first.status==.complete then
    let second := phaseWith test .mde first.state
    ⟨second.state,.mde,second.status,first.events++second.events⟩
  else first

def execute (k : Nat) := runWith gate (initial k)


theorem phase_facts (test : State→Bool) (phase : Phase) (s : State) :
    DLDS.Compression.Ancestry.AncestrySchedule.Trace phase s (phaseWith test phase s).state ∧
    ((phaseWith test phase s).status=.complete →
      pending phase (phaseWith test phase s).state.graph=[] ∧ test (phaseWith test phase s).state=true) := by
  have aux : ∀n s,s.graph.NODES.length=n →
      DLDS.Compression.Ancestry.AncestrySchedule.Trace phase s (phaseWith test phase s).state ∧
      ((phaseWith test phase s).status=.complete →
        pending phase (phaseWith test phase s).state.graph=[] ∧ test (phaseWith test phase s).state=true) := by
    intro n
    induction n using Nat.strong_induction_on with
    | h n ih =>
      intro s hn
      rw [phaseWith]
      split
      · exact ⟨.refl _,by simp⟩
      · rename_i pass
        split
        · rename_i empty
          exact ⟨.refl _,by intro _; exact ⟨empty,by simpa using pass⟩⟩
        · rename_i u v rest head
          split
          · exact ⟨.refl _,by simp⟩
          · rename_i a chosen
            have prior := ih a.next.graph.NODES.length (hn ▸ a.decreases) a.next rfl
            exact ⟨.step head chosen prior.1,prior.2⟩
  exact aux _ s rfl

/-- Both policies traverse identical complete MUE states and events. -/
theorem mue_equal {k s} (past : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s) :
    phaseWith gate .mue s=DLDS.Compression.Ancestry.AncestrySchedule.runPhase .mue s := by
  have aux : ∀n s,s.graph.NODES.length=n → DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s →
      phaseWith gate .mue s=DLDS.Compression.Ancestry.AncestrySchedule.runPhase .mue s := by
    intro n
    induction n using Nat.strong_induction_on with
    | h n ih =>
      intro s hn trace
      have prior := DLDS.Compression.Ancestry.AncestrySchedule.mue_every_prefix_ready trace
      have updated := seedFirst_gate (DLDS.Compression.Ancestry.AncestrySchedule.trace_frame trace (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k)) prior
      rw [phaseWith,DLDS.Compression.Ancestry.AncestrySchedule.runPhase]
      simp only [prior,updated,Bool.not_true,Bool.false_eq_true,ite_false]
      cases head : pending .mue s.graph with
      | nil => simp only [head]
      | cons pair rest =>
        rcases pair with ⟨u,v⟩
        simp only [head]
        cases chosen : DLDS.Compression.Ancestry.AncestrySchedule.action .mue s u v with
        | none => simp only [chosen]
        | some a =>
          simp only [chosen]
          rw [ih a.next.graph.NODES.length (hn ▸ a.decreases) a.next rfl
            (trace.transitive (.step head chosen (.refl _)))]
  exact aux _ s rfl past

theorem mde_trace_ready {k s z}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mde s z)
    (past : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mde (DLDS.Compression.Ancestry.AncestrySchedule.runPhase .mue (initial k)).state s)
    (ready : gate s=true) : gate z=true := by
  induction trace with
  | refl => exact ready
  | @step s z u v rest a head chosen tail ih =>
    exact ih (past.transitive (.step head chosen (.refl _)))
      (action_reading past head a chosen ready).2

theorem mde_every_prefix_ready {k s}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mde (DLDS.Compression.Ancestry.AncestrySchedule.runPhase .mue (initial k)).state s) : gate s=true := by
  have first := DLDS.Compression.Ancestry.AncestrySchedule.mue_output k
  exact mde_trace_ready trace (.refl _)
    (seedFirst_gate (DLDS.Compression.Ancestry.AncestrySchedule.trace_frame first.1 (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k)) first.2.2.1)

theorem mde_complete (k : Nat) (s : State)
    (past : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mde (DLDS.Compression.Ancestry.AncestrySchedule.runPhase .mue (initial k)).state s) :
    (phaseWith gate .mde s).status=.complete := by
  have aux : ∀n s,s.graph.NODES.length=n →
      DLDS.Compression.Ancestry.AncestrySchedule.Trace .mde (DLDS.Compression.Ancestry.AncestrySchedule.runPhase .mue (initial k)).state s →
      (phaseWith gate .mde s).status=.complete := by
    intro n
    induction n using Nat.strong_induction_on with
    | h n ih =>
      intro s hn trace
      have ready := mde_every_prefix_ready trace
      rw [phaseWith]
      simp only [ready,Bool.not_true,Bool.false_eq_true,ite_false]
      split
      · rfl
      · rename_i u v rest head
        have first := DLDS.Compression.Ancestry.AncestrySchedule.mue_output k
        obtain ⟨a,chosen⟩ := DLDS.Compression.Ancestry.AncestrySchedule.mde_trace_action k _ s first.1 first.2.1 trace u v rest head
        simp only [chosen]
        exact ih a.next.graph.NODES.length (hn ▸ a.decreases) a.next rfl
          (trace.transitive (.step head chosen (.refl _)))
  exact aux _ s rfl past


theorem execute_phases (k : Nat) :
    DLDS.Compression.Ancestry.AncestrySchedule.Trace .mde (DLDS.Compression.Ancestry.AncestrySchedule.runPhase .mue (initial k)).state (execute k).state ∧
    DLDS.Compression.Adaptive.Normal (execute k).state.graph ∧ gate (execute k).state=true := by
  have first : phaseWith gate .mue (initial k)=DLDS.Compression.Ancestry.AncestrySchedule.runPhase .mue (initial k) := mue_equal (.refl _)
  simp only [execute,runWith,first,DLDS.Compression.Ancestry.AncestrySchedule.mue_complete,beq_self_eq_true,ite_true]
  have facts := phase_facts gate .mde (DLDS.Compression.Ancestry.AncestrySchedule.runPhase .mue (initial k)).state
  have passed := facts.2 (mde_complete k _ (.refl _))
  exact ⟨facts.1,DLDS.Compression.SharingFamily.mde_pending_normal _ passed.1,passed.2⟩

end DLDS.Compression.Output
