import DLDS.Compression.SharingFamily.Uniform.Coverage.FreshCoverage

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem fresh_obstruction_none (s : State) (u v : Vertex) (obstruction : FreshObstruction s u v) :
    action .mue s u v=none := by
  rcases obstruction with ⟨fresh,lo,ro,left,right,same,leftArrivals,rightArrivals⟩
  change _root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph u=[lo] at left
  change _root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph v=[ro] at right
  have impossible (p : DLDS.Compression.Contraction.Plan) : DLDS.Compression.Contraction.plan s.graph u v≠.ok p := by
    intro accepted
    cases rk : DLDS.Compression.Contraction.freshKind s.graph v <;> cases lk : DLDS.Compression.Contraction.freshKind s.graph u <;>
      simp [DLDS.Compression.Contraction.plan,fresh,left,right,leftArrivals,rightArrivals,same,rk,lk] at accepted
    all_goals repeat' first | contradiction | split at accepted | dsimp at accepted
  have fanNone : (DLDS.Compression.Fan.plan s u v).toOption=none := by simp [DLDS.Compression.Fan.plan,fresh,Bind.bind,Except.bind]; rfl
  have jointNone : joint s u v=none := by simp only [joint,fanNone,Bind.bind,Option.bind]
  cases hp : DLDS.Compression.Contraction.plan s.graph u v with
  | ok p => exact False.elim (impossible p hp)
  | error err => simp [action,next,hp,jointNone]

theorem mue_no_action_iff {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) :
    action .mue s u v=none ↔ FreshObstruction s u v := by
  constructor
  · intro none
    by_contra absent
    obtain ⟨a,chosen⟩ := mue_action_of_no_fresh_obstruction trace head absent
    rw [none] at chosen; contradiction
  · exact fresh_obstruction_none s u v

theorem mue_blocked_iff_fresh (k : Nat) : (runPhase .mue (initial k)).status=.blocked ↔
    sharedGate (runPhase .mue (initial k)).state=true ∧
    ∃u v rest,pending .mue (runPhase .mue (initial k)).state.graph=(u,v)::rest ∧
      FreshObstruction (runPhase .mue (initial k)).state u v := by
  have trace := (phase_facts .mue (initial k)).1
  constructor
  · intro blocked
    have gate := (phase_status_gate .mue (initial k)).mpr (by rw [blocked]; decide)
    obtain ⟨u,v,rest,head,none⟩ := phase_blocked .mue (initial k) blocked
    exact ⟨gate,u,v,rest,head,(mue_no_action_iff trace head).mp none⟩
  · rintro ⟨gate,u,v,rest,head,_⟩
    cases status : (runPhase .mue (initial k)).status with
    | complete => have empty := ((phase_facts .mue (initial k)).2 status).1; rw [empty] at head; contradiction
    | blocked => rfl
    | semanticFailure => exact False.elim ((phase_status_gate .mue (initial k)).mp gate status)


end DLDS.Compression.Ancestry.AncestrySchedule
