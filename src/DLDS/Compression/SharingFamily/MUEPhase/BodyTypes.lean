import DLDS.Compression.Ancestry.Driver
import DLDS.Compression.SharingFamily.Coherence
import DLDS.Compression.SharingFamily.MUEPhase.BodySchema

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

def BodyTypes (s : State) : Prop := ∀x q,(x,q)∈s.productionList → introRule q=false →
  ∃shape : BodySchema,x.FORMULA=shape.formula ∧
    q.inputs.map (fun i=>i.port.FORMULA)=shape.inputs.map Prod.snd

theorem initial_body_types (k : Nat) : BodyTypes (initial k) := by
  intro x q entry notIntro
  obtain ⟨shape,formula,inputs⟩ := initial_entry_pattern k x q entry notIntro
  refine ⟨shape,formula,?_⟩
  simpa only [List.map_map,Function.comp_apply] using congrArg (List.map Prod.snd) inputs

theorem body_types_transport (s z : State) (f : Vertex→Vertex) (change : Vertex×Production→Production)
    (before : BodyTypes s) (productionList : z.productionList=s.productionList.map (fun e=>(f e.1,change e)))
    (formula : ∀x,(f x).FORMULA=x.FORMULA)
    (kind : ∀e,introRule (change e)=introRule e.2)
    (inputs : ∀e,(change e).inputs.map (fun i=>i.port.FORMULA)=e.2.inputs.map (fun i=>i.port.FORMULA)) :
    BodyTypes z := by
  intro x q entry notIntro
  rw [productionList] at entry
  obtain ⟨e,he,eq⟩ := List.mem_map.mp entry
  have target : f e.1=x := congrArg Prod.fst eq
  have rule : change e=q := congrArg Prod.snd eq
  subst x; subst q
  obtain ⟨shape,hf,hi⟩ := before e.1 e.2 he (by simpa only [kind] using notIntro)
  exact ⟨shape,(formula _).trans hf,(inputs e).trans hi⟩

theorem deduction_body_types (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (same : u.FORMULA=v.FORMULA) (before : BodyTypes s) : BodyTypes (deduction s u v p) := by
  apply body_types_transport s _ (location u v) (transportProduction (deductionGraph s.graph u v p) u v p)
    before rfl (location_formula u v same)
  · rintro ⟨x,q⟩; cases q <;> rfl
  · rintro ⟨x,q⟩
    cases q <;> simp [transportProduction,Rule.inputs,transportUse,location_formula u v same]

theorem fan_body_types (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (same : u.FORMULA=v.FORMULA) (before : BodyTypes s) : BodyTypes (DLDS.Compression.Fan.applyPlan s u v p) := by
  have use (x : Vertex) (i : Use Vertex) : (DLDS.Compression.Fan.useMap u v p x i).port.FORMULA=i.port.FORMULA := by
    unfold DLDS.Compression.Fan.useMap
    split <;> exact location_formula u v same _
  apply body_types_transport s _ (location u v) (DLDS.Compression.Fan.production (DLDS.Compression.Fan.graph s.graph u v p) u v p)
    before rfl (location_formula u v same)
  · rintro ⟨x,q⟩; cases q <;> rfl
  · rintro ⟨x,q⟩; cases q <;> simp [DLDS.Compression.Fan.production,Rule.inputs,use]

theorem recolour_body_types (s : State) (selected : Deduction) (before : BodyTypes s) :
    BodyTypes (DLDS.Compression.JointRecolour.apply s selected) := by
  have use (x : Vertex) (i : Use Vertex) : (DLDS.Compression.JointRecolour.useMap selected x i).port.FORMULA=i.port.FORMULA := by
    unfold DLDS.Compression.JointRecolour.useMap
    split <;> rfl
  apply body_types_transport s _ id (DLDS.Compression.JointRecolour.production (DLDS.Compression.JointRecolour.graph s.graph selected) selected)
    before rfl (fun _=>rfl)
  · rintro ⟨x,q⟩; cases q <;> rfl
  · rintro ⟨x,q⟩; cases q <;> simp [DLDS.Compression.JointRecolour.production,Rule.inputs,use]

theorem joint_body_types (s : State) (u v : Vertex) (z : State) (before : BodyTypes s)
    (same : u.FORMULA=v.FORMULA) (chosen : joint s u v=some z) : BodyTypes z := by
  unfold joint at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption,Bind.bind,Option.bind] at chosen
    cases hc : p.common with
    | nil => simp [hc] at chosen
    | cons common rest =>
      simp only [hc] at chosen
      split at chosen
      · contradiction
      · split at chosen
        · cases chosen; exact recolour_body_types _ _ (fan_body_types s u v p same before)
        · contradiction

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_next_body_types {s u v name z} (before : BodyTypes s) (same : u.FORMULA=v.FORMULA)
    (chosen : next .mue s u v=some (name,z)) : BodyTypes z := by
  simp only [next] at chosen
  split at chosen
  · rename_i p hp
    split at chosen
    · cases chosen; exact deduction_body_types s u v p same before
    · contradiction
  · cases h : joint s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact joint_body_types s u v out before same h

theorem mue_action_body_types {s u v rest} (before : BodyTypes s)
    (head : pending .mue s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action .mue s u v=some a) : BodyTypes a.next := by
  have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mue_next_body_types before pair.2.2.2.2 h
    · contradiction

theorem mue_trace_body_types {s z} (trace : Trace .mue s z) (before : BodyTypes s) : BodyTypes z := by
  induction trace with
  | refl => exact before
  | step head chosen tail ih => exact ih (mue_action_body_types before head _ chosen)

theorem mue_body_types {k s} (trace : Trace .mue (initial k) s) : BodyTypes s :=
  mue_trace_body_types trace (initial_body_types k)

end DLDS.Compression.Ancestry.AncestrySchedule
