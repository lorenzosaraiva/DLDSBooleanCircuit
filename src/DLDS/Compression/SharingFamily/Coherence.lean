import DLDS.Compression.Driver.AdaptiveGeometry
import DLDS.Compression.Driver.Family
import DLDS.Compression.Rules.FanCoherence
import DLDS.Compression.Rules.JointRecolourProperties

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion
namespace DLDS.Compression.SharingFamily
deriving instance ReflBEq, LawfulBEq for Phase
deriving instance ReflBEq, LawfulBEq for Status


inductive Trace (phase : Phase) : State → State → Prop
  | refl (s) : Trace phase s s
  | step {s z : State} {u v rest} {a : DLDS.Compression.Adaptive.Action s}
      (pendingEq : pending phase s.graph=(u,v)::rest)
      (chosen : action phase s u v=some a)
      (tail : Trace phase a.next z) : Trace phase s z


theorem mde_pending_normal (d : Graph) (empty : pending .mde d=[]) : DLDS.Compression.Adaptive.Normal d := by
  have size := congrArg List.length empty
  simp only [pending,beq_self_eq_true,Bool.true_or,List.filter_true,
    List.length_mergeSort,List.length_nil] at size
  exact List.length_eq_zero_iff.mp size


end DLDS.Compression.SharingFamily

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
open DLDS.Flow.AuthorizedDependencyCoherence DLDS.Compression.SharingDependencyCoherence
namespace DLDS.Compression.SharingFamily

theorem pending_pair (phase : Phase) (d : Graph) (u v : Vertex)
    (member : (u,v)∈pending phase d) :
    u∈d.NODES ∧ v∈d.NODES ∧ u≠v ∧ u.LEVEL=v.LEVEL ∧ u.FORMULA=v.FORMULA := by
  simp only [pending,List.mem_mergeSort,List.mem_filter] at member
  exact DLDS.Compression.Adaptive.pair_sound _ u v member.1

theorem joint_coherent (k : Nat) (s : State) (u v : Vertex) (z : State)
    (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (before : ProductionsCoherent s.productionList (Γ k)) (chosen : joint s u v=some z) :
    ProductionsCoherent z.productionList (Γ k) := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    exact DLDS.Compression.JointRecolour.coherent _ _ (Γ k) (DLDS.Compression.Fan.applyPlan_coherent k s u v _ lev form before)

theorem mdeState_coherent (k : Nat) (s : State) (u v : Vertex) (d : Graph)
    (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (before : ProductionsCoherent s.productionList (Γ k)) : ProductionsCoherent (mdeState s u v d).productionList (Γ k) :=
  DLDS.Compression.Fan.prior_mde_coherent k _ s u v lev form before

theorem extended_coherent (k : Nat) (s : State) (u v : Vertex) (z : State)
    (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (before : ProductionsCoherent s.productionList (Γ k)) (chosen : mdeExtended s u v=some z) :
    ProductionsCoherent z.productionList (Γ k) := by
  unfold mdeExtended at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    exact mdeState_coherent k s u v _ lev form before


end DLDS.Compression.SharingFamily

end
