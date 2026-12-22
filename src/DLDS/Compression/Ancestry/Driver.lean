import DLDS.Compression.Ancestry.ContractionRule
import DLDS.Compression.Driver.Family

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow
namespace DLDS.Compression.Ancestry.AncestrySchedule

/-- In the MUE phase, writes ancestry for a supported contraction plan or tries the joint rule when planning returns an error. In the MDE phase it delegates to the sharing-family step. -/

def next (phase : Phase) (s : State) (u v : Vertex) : Option (String × State) :=
  match phase with
  | .mue => match DLDS.Compression.Contraction.plan s.graph u v with
    | .ok p => if DLDS.Compression.SharingActions.supported p then some (p.ruleName++"+ancestry-paths",deduction s u v p) else none
    | .error _ => (DLDS.Compression.SharingFamily.joint s u v).map fun d => ("joint-common-lambda",d)
  | .mde => DLDS.Compression.SharingFamily.next .mde s u v

def action (phase : Phase) (s : State) (u v : Vertex) : Option (DLDS.Compression.Adaptive.Action s) := do
  let (name,d) ← next phase s u v
  if smaller : d.graph.NODES.length<s.graph.NODES.length then some ⟨u,v,name,d,smaller⟩ else none

def runPhase (phase : Phase) (s : State) : Result :=
  if !sharedGate s then ⟨s,phase,.semanticFailure,[]⟩ else
  match pending phase s.graph with
  | [] => ⟨s,phase,.complete,[]⟩
  | (u,v)::_ => match action phase s u v with
    | none => ⟨s,phase,.blocked,[]⟩
    | some a =>
      let result := runPhase phase a.next
      ⟨result.state,phase,result.status,⟨phase,u.NUMBER,v.NUMBER,a.name⟩::result.events⟩
termination_by s.graph.NODES.length
decreasing_by exact a.decreases


inductive Trace (phase : Phase) : State → State → Prop
  | refl (s) : Trace phase s s
  | step {s z : State} {u v rest} {a : DLDS.Compression.Adaptive.Action s}
      (head : pending phase s.graph=(u,v)::rest) (chosen : action phase s u v=some a)
      (tail : Trace phase a.next z) : Trace phase s z

theorem phase_facts (phase : Phase) (s : State) :
    Trace phase s (runPhase phase s).state ∧
    ((runPhase phase s).status=.complete →
      pending phase (runPhase phase s).state.graph=[] ∧ sharedGate (runPhase phase s).state=true) := by
  have aux : ∀ n s, s.graph.NODES.length=n →
      Trace phase s (runPhase phase s).state ∧
      ((runPhase phase s).status=.complete →
        pending phase (runPhase phase s).state.graph=[] ∧ sharedGate (runPhase phase s).state=true) := by
    intro n
    induction n using Nat.strong_induction_on with
    | h n ih =>
      intro s hn
      rw [runPhase]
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


end DLDS.Compression.Ancestry.AncestrySchedule
