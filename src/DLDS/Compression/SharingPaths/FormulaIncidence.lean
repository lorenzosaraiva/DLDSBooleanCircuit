import DLDS.Size.Graph.CombinedRoutesNodeParameters
import DLDS.Compression.SharingPaths.TerminalDischarge
 

namespace DLDS.Size.SharingFamily
open DLDS.Compression DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Compression.Ancestry.Uniform
open DLDS.Flow DLDS.Flow.ProductionRows DLDS.Flow.ProductionFlow
open DLDS.Compression.Ancestry.AncestrySchedule


/-- A marked vertex and every deduction can be traced back at the same levels and formulas. -/
def FormulaIncidence (d z : Graph) : Prop :=
  (∀ x∈z.NODES,x.HYPOTHESIS=true → ∃ y∈d.NODES,y.HYPOTHESIS=true ∧ _root_.DLDS.Flow.Size.shapeKey y=_root_.DLDS.Flow.Size.shapeKey x) ∧
  ∀ e∈z.EDGES,∃ p∈d.EDGES,_root_.DLDS.Flow.Size.shapeKey p.START=_root_.DLDS.Flow.Size.shapeKey e.START ∧ _root_.DLDS.Flow.Size.shapeKey p.END=_root_.DLDS.Flow.Size.shapeKey e.END

private theorem incidence_trans {a b c} (h : FormulaIncidence a b) (j : FormulaIncidence b c) : FormulaIncidence a c := by
  constructor
  · intro x hx flag
    obtain ⟨y,hy,mark,key⟩ := j.1 x hx flag
    obtain ⟨z,hz,mk,ky⟩ := h.1 y hy mark
    exact ⟨z,hz,mk,ky.trans key⟩
  · intro e he
    obtain ⟨p,hp,l,r⟩ := j.2 e he
    obtain ⟨f,hf,a,b⟩ := h.2 p hp
    exact ⟨f,hf,a.trans l,b.trans r⟩

private theorem mapped_incidence {d z u v fresh f change} (mp : CollapseMap d z u v fresh f change)
    (hu : u∈d.NODES) (hv : v∈d.NODES)
    (levels : ∀ x,(f x).LEVEL=x.LEVEL)
    (flag : fresh.HYPOTHESIS=true → u.HYPOTHESIS=true ∨ v.HYPOTHESIS=true) : FormulaIncidence d z := by
  have key (x) : _root_.DLDS.Flow.Size.shapeKey (f x)=_root_.DLDS.Flow.Size.shapeKey x := Prod.ext (levels _) (mp.formula _)
  constructor
  · intro x hx mark
    obtain ⟨p,hp,rfl⟩ := mp.nodes x hx
    by_cases eq : f p=fresh
    · rcases flag (eq ▸ mark) with left | right
      · exact ⟨u,hu,left,by rw [← key u,mp.left,eq]⟩
      · exact ⟨v,hv,right,by rw [← key v,mp.right,eq]⟩
    · exact ⟨p,hp,mp.fixed eq ▸ mark,(key p).symm⟩
  · intro e he
    obtain ⟨p,hp,rfl⟩ := mp.edges e he
    exact ⟨p,hp,by rw [mp.start,key],by rw [mp.finish,key]⟩

private theorem next_incidence {phase s u v name z} (pair : (u,v)∈pending phase s.graph)
    (chosen : Ancestry.AncestrySchedule.next phase s u v=some (name,z)) : FormulaIncidence s.graph z.graph := by
  obtain ⟨hu,hv,ne,lv,form⟩ := pending_pair _ _ _ _ pair
  cases phase with
  | mue =>
    obtain ⟨_,mp⟩ := mue_next_map ne form chosen
    exact mapped_incidence mp hu hv (Fan.location_level u v lv) (fun h => Bool.or_eq_true_iff.mp h)
  | mde =>
    obtain ⟨l,r,model⟩ := Ancestry.Existence.next_model _ _ _ _ _ chosen
    rw [model.1]
    exact mapped_incidence (mde_collapse s u v l r form) hu hv (mde_level u v lv)
      (fun _ => Or.inl (Bool.and_eq_true_iff.mp model.2.1).1)

private theorem trace_incidence {phase s z} (trace : Ancestry.AncestrySchedule.Trace phase s z) : FormulaIncidence s.graph z.graph := by
  induction trace with
  | refl => exact ⟨fun x hx flag => ⟨x,hx,flag,rfl⟩,fun e he => ⟨e,he,rfl,rfl⟩⟩
  | @step parent _ u v _ a head chosen _ ih =>
    have pair : (u,v)∈pending phase parent.graph := by rw [head];simp
    unfold Ancestry.AncestrySchedule.action at chosen
    cases h : Ancestry.AncestrySchedule.next phase parent u v with
    | none => simp [h] at chosen
    | some out =>
      rcases out with ⟨name,z⟩
      simp only [h,Bind.bind,Option.bind] at chosen
      split at chosen
      · cases chosen;exact incidence_trans (next_incidence pair h) ih
      · contradiction

/-- Extend the input incidence relation along an arbitrary scheduled trace. -/
theorem trace_formula_incidence {d phase s z} (prior : FormulaIncidence d s.graph)
    (trace : Ancestry.AncestrySchedule.Trace phase s z) : FormulaIncidence d z.graph :=
  incidence_trans prior (trace_incidence trace)

theorem completed_formula_incidence (k : Nat) : FormulaIncidence (initial k).graph (Output.execute k).state.graph :=
  incidence_trans (trace_incidence (mue_output k).1) (trace_incidence (Output.execute_phases k).1)
end DLDS.Size.SharingFamily
