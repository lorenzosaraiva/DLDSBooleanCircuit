import DLDS.Compression.ContractionScan.Driver
 

namespace DLDS.Compression.ContractionScan
open Fusion SharingFamily HorizontalCompressionInput DLDS.Flow

private theorem fallback_independent (goal : Formula) (g : Graph) (a b : _root_.DLDS.Flow.ProductionList)
    (u v : Vertex) (earlier : Reason × String) :
    (fallback goal ⟨g,a⟩ u v earlier).map (fun x => (x.name,x.next.graph)) =
    (fallback goal ⟨g,b⟩ u v earlier).map (fun x => (x.name,x.next.graph)) := by
  cases shared : DistinctUses.hasSharedAndSeparateConsumers g u v <;>
    cases plan : DistinctUses.distinctPlan g u v <;>
    simp only [fallback,DistinctUses.plan,shared,plan,Bool.not_true,Bool.not_false,
      Bool.false_eq_true,if_false,if_true,Bind.bind,Except.bind,pure,Except.pure,
      Except.mapError,Ancestry.deduction] <;> try rfl
  split <;> try rfl
  dsimp only [Admission.checkAction,goalCheck,Output.exportState]
  split <;> try rfl
  split <;> rfl

private theorem map_catch {ε α β : Type} (f : α → β) (x : Except ε α) (recover : ε → Except ε α) :
    (x.tryCatch recover).map f = (x.map f).tryCatch (fun e => (recover e).map f) := by
  cases x <;> rfl

theorem next_graph_independent (goal : Formula) (phase : Phase) (g : Graph)
    (a b : _root_.DLDS.Flow.ProductionList) (u v : Vertex) :
    (trial goal phase ⟨g,a⟩ u v).map (fun x => (x.name,x.next.graph)) =
    (trial goal phase ⟨g,b⟩ u v).map (fun x => (x.name,x.next.graph)) := by
  unfold trial
  rw [map_catch,map_catch,Admission.ordinary_trial_independent goal phase g a b u v]
  exact congrArg _ (funext (fallback_independent goal g a b u v))

theorem _root_.DLDS.Compression.compressPairwise_eq_compressPairwiseGraph (t : DLDS.NaturalDeduction.Tree) :
    compressPairwise t = compressPairwiseGraph t.conclusion (ndTreeToGraph t) := by
  let stage := fun p (s : State) => DistinctUses.scanWith p (trial t.conclusion p) s [] (pending p s.graph)
  let a := (stage .mue (initial t)).state
  let b := (stage .mue ⟨ndTreeToGraph t,[]⟩).state
  have eq : a.graph=b.graph :=
    scan_independent .mue _ (next_graph_independent t.conclusion .mue) (initial t) [] _ []
  have second := scan_independent .mde _ (next_graph_independent t.conclusion .mde) a [] (pending .mde a.graph) b.productionList
  change (stage .mde a).state.graph=(stage .mde b).state.graph
  simpa only [stage,eq] using second

open private decreasingUse from DLDS.Compression.ContractionScan.Driver

private theorem rules_independent (phase : Phase) (g : Graph) (a b : DLDS.Flow.ProductionList) (u v : Vertex) :
    (rulesStep phase ⟨g,a⟩ u v).map (fun x => (x.name,x.next.graph)) =
    (rulesStep phase ⟨g,b⟩ u v).map (fun x => (x.name,x.next.graph)) := by
  have eq := Admission.next_graph_independent phase g a b u v
  unfold rulesStep
  cases ha : EmptyRoute.action phase ⟨g,a⟩ u v <;> cases hb : EmptyRoute.action phase ⟨g,b⟩ u v
  · cases sh : DistinctUses.hasSharedAndSeparateConsumers g u v <;>
      cases pp : DistinctUses.distinctPlan g u v <;>
      simp only [DistinctUses.plan,sh,pp,Bool.not_true,Bool.not_false,Bool.false_eq_true,
        if_false,if_true,Bind.bind,Except.bind,pure,Except.pure,Option.orElse,Except.toOption,
        Option.bind_some,Option.bind_none,decreasingUse,Ancestry.deduction] <;> try rfl
    all_goals split <;> rfl
  · simp [ha,hb] at eq
  · simp [ha,hb] at eq
  · simpa [ha,hb,Option.orElse,Option.elim,Except.map] using eq

theorem _root_.DLDS.Compression.compress_eq_compressGraph (t : DLDS.NaturalDeduction.Tree) :
    compress t = compressGraph t.conclusion (ndTreeToGraph t) := by
  have rules : compressRules t = (runWith rulesStep ⟨ndTreeToGraph t,[]⟩).state.graph := by
    let stage := fun p (s : State) => DistinctUses.scanWith p (rulesStep p) s [] (pending p s.graph)
    let a := (stage .mue (initial t)).state
    let b := (stage .mue ⟨ndTreeToGraph t,[]⟩).state
    have eq : a.graph=b.graph :=
      scan_independent .mue _ (rules_independent .mue) (initial t) [] _ []
    have second := scan_independent .mde _ (rules_independent .mde) a [] (pending .mde a.graph) b.productionList
    change (stage .mde a).state.graph=(stage .mde b).state.graph
    simpa only [stage,eq] using second
  unfold compress compressGraph accepted
  simp only [rules, compressPairwise_eq_compressPairwiseGraph]

end DLDS.Compression.ContractionScan
