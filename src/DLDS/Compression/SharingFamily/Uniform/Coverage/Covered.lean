import DLDS.Compression.SharingFamily.Uniform.Coverage.SourceMaps
import DLDS.Compression.SharingFamily.Uniform.Frame
import DLDS.Flow.Receiver.PriorityVerification

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Compression.Ancestry.Uniform

def TargetCovered (s : State) : Prop := ∀ x∈s.graph.NODES,∃ q,(x,q)∈s.productionList
def HypPlain (productionList : _root_.DLDS.Flow.ProductionList) : Prop := ∀ x ss,(x,.hyp ss)∈productionList → .plain∈ss

theorem target_map (s z : State) (f : Vertex → Vertex) (rewrite : Vertex × Production → Production)
    (nodes : ∀x∈z.graph.NODES,∃prior∈s.graph.NODES,f prior=x)
    (productionList : z.productionList=s.productionList.map (fun e=>(f e.1,rewrite e))) (before : TargetCovered s) : TargetCovered z := by
  intro x hx
  obtain ⟨prior,ho,rfl⟩ := nodes x hx
  obtain ⟨q,hq⟩ := before prior ho
  refine ⟨rewrite (prior,q),?_⟩
  rw [productionList]
  exact List.mem_map.mpr ⟨(prior,q),hq,rfl⟩

theorem deduction_covered (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (before : TargetCovered s) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) : TargetCovered (deduction s u v p) :=
  target_map s _ _ _ (deduction_collapse s u v p matched).nodes rfl before

theorem fan_covered (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (before : TargetCovered s) (different : u≠v) (same : u.FORMULA=v.FORMULA)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) : TargetCovered (DLDS.Compression.Fan.applyPlan s u v p) :=
  target_map s _ _ _ (fan_collapse s u v p different same matched).nodes rfl before

theorem recolour_covered (s : State) (selected : Deduction) (before : TargetCovered s) :
    TargetCovered (DLDS.Compression.JointRecolour.apply s selected) :=
  target_map s _ id _ (fun x hx=>⟨x,hx,rfl⟩) rfl before

theorem deduction_plain (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) : HypPlain (deduction s u v p).productionList := by
  intro x ss member
  obtain ⟨⟨prior,q⟩,_,eq⟩ := List.mem_map.mp member
  cases q <;> simp [transportProduction] at eq
  · rcases eq with ⟨rfl,rfl⟩; simp


theorem recolour_plain (s : State) (selected : Deduction) : HypPlain (DLDS.Compression.JointRecolour.apply s selected).productionList := by
  intro x ss member
  obtain ⟨⟨prior,q⟩,_,eq⟩ := List.mem_map.mp member
  cases q <;> simp [DLDS.Compression.JointRecolour.production] at eq
  · rcases eq with ⟨rfl,rfl⟩; simp

theorem joint_covered_plain (s : State) (u v : Vertex) (z : State)
    (before : TargetCovered s) (different : u≠v) (same : u.FORMULA=v.FORMULA)
    (chosen : joint s u v=some z) : TargetCovered z ∧ HypPlain z.productionList := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error message => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals
      cases chosen
      exact ⟨recolour_covered _ _ (fan_covered s u v p before different same hp),recolour_plain _ _⟩

theorem covered_selected {k s} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (covered : TargetCovered s)
    (x : Vertex) (listed : x∈s.graph.NODES) : ∃q,Selected s.productionList s.graph x q := by
  obtain ⟨q,hq⟩ := covered x listed
  have auth := List.all_eq_true.mp frame.incidence.authorized (x,q) hq
  exact ⟨q,hq,(DLDS.Compression.SharingFamily.Preservation.and_true.mp auth).2⟩

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_next_covered {s u v name z} (before : TargetCovered s)
    (member : (u,v)∈pending .mue s.graph) (chosen : next .mue s u v=some (name,z)) :
    TargetCovered z ∧ HypPlain z.productionList := by
  have pair := pending_pair .mue s.graph u v member
  simp only [next] at chosen
  split at chosen
  · rename_i p hp
    split at chosen
    · cases chosen; exact ⟨deduction_covered s u v p before hp,deduction_plain s u v p⟩
    · contradiction
  · cases h : joint s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact joint_covered_plain s u v out before pair.2.2.1 pair.2.2.2.2 h

theorem mue_action_covered {s u v rest} (before : TargetCovered s)
    (head : pending .mue s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action .mue s u v=some a) : TargetCovered a.next ∧ HypPlain a.next.productionList := by
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mue_next_covered before (by rw [head]; simp) h
    · contradiction

theorem mue_trace_covered {s z} (trace : Trace .mue s z) (before : TargetCovered s) (plain : HypPlain s.productionList) :
    TargetCovered z ∧ HypPlain z.productionList := by
  induction trace with
  | refl => exact ⟨before,plain⟩
  | @step s z u v rest a head chosen tail ih =>
    have child := mue_action_covered before head a chosen
    exact ih child.1 child.2

theorem initial_covered (k : Nat) : TargetCovered (initial k) ∧ HypPlain (initial k).productionList := by
  constructor
  · intro x hx
    change x∈(encodeNDTreeAt (DLDS.Size.SharingFamily.tree k) 0 1).nodes at hx
    rw [←placement_nodes] at hx
    obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hx
    exact ⟨_,List.mem_map.mpr ⟨p,hp,rfl⟩⟩
  · intro x ss member
    change (x,Rule.hyp ss)∈treeProductions (DLDS.Size.SharingFamily.tree k) at member
    obtain ⟨p,hp,eq⟩ := List.mem_map.mp member
    have plain := DLDS.Compression.CoherentQuotient.plain_map (placement (DLDS.Size.SharingFamily.tree k) 0 1) _ (DLDS.Compression.CoherentQuotient.tree_plain (DLDS.Size.SharingFamily.tree k) p)
    have ruleEq := congrArg Prod.snd eq
    change ((treeSpec (DLDS.Size.SharingFamily.tree k)).rule p).map (placement (DLDS.Size.SharingFamily.tree k) 0 1)=.hyp ss at ruleEq
    rw [ruleEq] at plain
    change ss=[.plain] at plain
    simp [plain]

end DLDS.Compression.Ancestry.AncestrySchedule
