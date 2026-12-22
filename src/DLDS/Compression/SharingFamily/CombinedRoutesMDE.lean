import DLDS.Compression.Driver.CombinedRoutesClosure
import DLDS.Compression.SharingFamily.MDEExistenceModel
import DLDS.Compression.SharingFamily.MUEPhase.MUE

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.ReadingTrees
open DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Output

theorem mde_routes (s : State) (u v : Vertex) (l r : Deduction)
    (inc : DLDS.Compression.SharingFamily.Preservation.Incidence s) (seeds : DerivedAddresses s)
    (hu : u∈s.graph.NODES) (different : u≠v) (same : u.FORMULA=v.FORMULA) :
    let z := mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)
    ∀ fuel x,x∈s.graph.NODES → evaluate s.productionList s.graph fuel x ⊆
      evaluate z.productionList z.graph fuel (mdeLoc u v x) := by
  dsimp only
  let z := mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)
  intro fuel
  induction fuel with
  | zero => intro x hx pair member; contradiction
  | succ fuel ih =>
    intro x hx pair member
    cases (DLDS.Flow.ProductionRows.mem_step_iff _ _ _ _ _).mp member with
    | hyp selected hs =>
      exact DLDS.Flow.SeedFirstProduction.step_subset _ _ _ _
        (mde_source_contribution s u v _ same x _ selected _ hs
          (evaluate z.productionList z.graph fuel))
    | intro selected input crossing word =>
      rename_i a i ss ri tail w
      have listed := selected_input_listed s inc x _ selected i (by simp [Rule.inputs])
      have priorSeeds : ss=addresses s.graph x := seeds _ selected.1
      apply (DLDS.Flow.ProductionRows.mem_step_iff _ _ _ _ _).mpr
      refine .intro (mde_selected s u v x l r same hu different inc.authorized _ selected)
        (ih _ listed input) (by simpa [cross,Use.map] using crossing) ?_
      have out := words_mono (i.colour==0) tail (addresses s.graph x)
        (addresses z.graph (mdeLoc u v x)) (mde_seed_extension s u v x _) (priorSeeds ▸ word)
      simpa only [Rule.map,DLDS.Compression.Ancestry.Uniform.addressRule,Use.map] using out
    | elim selected hm hn cm cn word =>
      rename_i m n ss rm rn tail w
      have hmList := selected_input_listed s inc x _ selected m (by simp [Rule.inputs])
      have hnList := selected_input_listed s inc x _ selected n (by simp [Rule.inputs])
      have priorSeeds : ss=addresses s.graph x := seeds _ selected.1
      apply (DLDS.Flow.ProductionRows.mem_step_iff _ _ _ _ _).mpr
      refine .elim (mde_selected s u v x l r same hu different inc.authorized _ selected)
        (ih _ hmList hm) (ih _ hnList hn)
        (by simpa [cross,Use.map] using cm) (by simpa [cross,Use.map] using cn) ?_
      have out := words_mono (m.colour==0 && n.colour==0) tail (addresses s.graph x)
        (addresses z.graph (mdeLoc u v x))
        (mde_seed_extension s u v x _) (priorSeeds ▸ word)
      simpa only [Rule.map,DLDS.Compression.Ancestry.Uniform.addressRule,Use.map] using out

theorem action_reading {k : Nat} {s : State} {u v : Vertex} {rest : List (Vertex×Vertex)}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mde (DLDS.Compression.Ancestry.AncestrySchedule.runPhase .mue (initial k)).state s)
    (head : pending .mde s.graph=(u,v)::rest)
    (a : DLDS.Compression.Adaptive.Action s) (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action .mde s u v=some a)
    (parent : gate s=true) :
    (∃out payload,vertex out=DLDS.Compression.SharingFamily.Prefix.originalRoot k ∧
      _root_.DLDS.Flow.ProductionReadings.Yields a.next.productionList a.next.graph out payload) ∧ gate a.next=true := by
  have first := (DLDS.Compression.Ancestry.AncestrySchedule.mue_output k).1
  have frame := DLDS.Compression.Ancestry.AncestrySchedule.trace_frame trace (DLDS.Compression.Ancestry.AncestrySchedule.trace_frame first (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k))
  have seeds := DLDS.Compression.Ancestry.AncestrySchedule.trace_addresses trace (DLDS.Compression.Ancestry.AncestrySchedule.trace_addresses first (initial_addresses k))
  have pair := pending_pair .mde s.graph u v (by rw [head]; simp)
  obtain ⟨l,r,model⟩ := DLDS.Compression.Ancestry.Existence.action_model s u v a chosen
  have lifted := mde_routes s u v l r frame.incidence seeds pair.1 pair.2.2.1 pair.2.2.2.2
  have positive := pending_positive frame (show (u,v)∈pending .mde s.graph by rw [head]; simp)
  have rootFixed : mdeLoc u v (DLDS.Compression.SharingFamily.Prefix.originalRoot k)=DLDS.Compression.SharingFamily.Prefix.originalRoot k := by
    apply DLDS.Compression.Ancestry.Uniform.mde_fixed <;> intro eq <;>
      have lev:=congrArg Vertex.LEVEL eq <;> rw [DLDS.Compression.SharingFamily.Prefix.root_level] at lev <;> omega
  obtain ⟨prior,member⟩ := List.exists_mem_of_ne_nil _ ((gate_iff_live frame).mp parent)
  have ho := lifted (stdFuel s.graph) _ frame.shape.1 member
  rw [←model.1,rootFixed] at ho
  obtain ⟨t,place,reading⟩ := DLDS.Flow.ProductionReadings.evaluateAt_payload _ _ _ _ _ ho
  have child := DLDS.Compression.Ancestry.AncestrySchedule.action_frame frame head a chosen
  have standard := route_at_standard child _ child.shape.1 _ _ ho
  exact ⟨⟨t,prior,place,reading⟩,(gate_iff_live child).mpr (List.ne_nil_of_mem standard)⟩


end DLDS.Compression.Output
