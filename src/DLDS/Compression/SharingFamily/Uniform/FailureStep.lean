import DLDS.Compression.Ancestry.Driver

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.AncestrySchedule


theorem phase_failure_step (phase : Phase) (s : State) (ready : sharedGate s=true)
    (failed : (runPhase phase s).status=.semanticFailure) :
    ∃parent u v rest,∃a : DLDS.Compression.Adaptive.Action parent,Trace phase s parent ∧ sharedGate parent=true ∧
      pending phase parent.graph=(u,v)::rest ∧ action phase parent u v=some a ∧
      sharedGate a.next=false ∧ (runPhase phase s).state=a.next := by
  have aux : ∀n s,s.graph.NODES.length=n → sharedGate s=true → (runPhase phase s).status=.semanticFailure →
      ∃parent u v rest,∃a : DLDS.Compression.Adaptive.Action parent,Trace phase s parent ∧ sharedGate parent=true ∧
        pending phase parent.graph=(u,v)::rest ∧ action phase parent u v=some a ∧
        sharedGate a.next=false ∧ (runPhase phase s).state=a.next := by
    intro n
    induction n using Nat.strong_induction_on with
    | h n ih =>
      intro s size pass fail
      cases head : pending phase s.graph with
      | nil => simp [runPhase,pass,head] at fail
      | cons pair rest =>
        rcases pair with ⟨u,v⟩
        cases chosen : action phase s u v with
        | none => simp [runPhase,pass,head,chosen] at fail
        | some a =>
          have resultState : (runPhase phase s).state=(runPhase phase a.next).state := by rw [runPhase]; simp [pass,head,chosen]
          have resultStatus : (runPhase phase s).status=(runPhase phase a.next).status := by rw [runPhase]; simp [pass,head,chosen]
          have childFail := resultStatus.symm.trans fail
          by_cases childPass : sharedGate a.next=true
          · obtain ⟨parent,x,y,tail,b,trace,parentPass,nextHead,nextChosen,bad,last⟩ :=
              ih a.next.graph.NODES.length (size ▸ a.decreases) a.next rfl childPass childFail
            exact ⟨parent,x,y,tail,b,.step head chosen trace,parentPass,nextHead,nextChosen,bad,resultState.trans last⟩
          · have bad : sharedGate a.next=false := Bool.eq_false_iff.mpr childPass
            have stopped : (runPhase phase a.next).state=a.next := by rw [runPhase]; simp [bad]
            exact ⟨s,u,v,rest,a,.refl _,pass,head,chosen,bad,resultState.trans stopped⟩
  exact aux _ s rfl ready failed


end DLDS.Compression.Ancestry.AncestrySchedule
