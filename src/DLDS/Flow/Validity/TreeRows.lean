import DLDS.Flow.Validity.ProductionRoutes
import DLDS.Flow.Validity.TreeGraphValidity

 

namespace DLDS.Flow
open Routes DLDS.Compression.HorizontalCompressionInput DLDS.Flow.Semantic DLDS.Flow.FlowBranchingGridBridge

/-- A closed proof of (A → A → A) → A → A → A with a function-valued elimination. -/
def functionEliminationTree : DLDS.NaturalDeduction.Tree :=
  let a := Formula.atom "A"
  let f := a >> (a >> a)
  .intro f f (.intro a (a >> a) (.elim a (a >> a) (.hyp f) (.hyp a)))

/-- At the elimination vertex the minor premise alone can also introduce A → A. -/
def functionEliminationVertex : Vertex :=
  let a := Formula.atom "A"
  Vertex.node 3 2 (a >> a) false false []


set_option maxRecDepth 40000 in
set_option maxHeartbeats 4000000 in
/-- Even membership of routes can differ on a well-formed closed tree. -/
theorem tree_rows_productions_counterexample :
    let t := functionEliminationTree
    let g := ndTreeToGraph t
    let v := functionEliminationVertex
    t.wellFormedB = true ∧ t.dependencies = [] ∧ v ∈ g.NODES ∧
      ([],[]) ∈ _root_.DLDS.Compression.Output.evaluate (productions g) g (stdFuel g) v ∧
      ([],[]) ∉ _root_.DLDS.Compression.Output.evaluate (ProductionRows.treeProductions t) g (stdFuel g) v := by
  let a := Formula.atom "A"
  let f := a >> (a >> a)
  let body : DLDS.NaturalDeduction.Tree := .elim a (a >> a) (.hyp f) (.hyp a)
  let inner : DLDS.NaturalDeduction.Tree := .intro a (a >> a) body
  let t := functionEliminationTree
  let g := ndTreeToGraph t
  let v := functionEliminationVertex
  let z := Vertex.node 5 3 a true false []
  let u : ProductionFlow.Use Vertex := ⟨z,0,[a]⟩
  let tb : _root_.DLDS.Flow.ProductionList := [(v,.intro a u []),(z,.hyp [.plain])]
  have wf : t.wellFormedB = true := by
    simp [t,functionEliminationTree,DLDS.NaturalDeduction.Tree.wellFormedB,DLDS.NaturalDeduction.Tree.conclusion]
  have mem : v ∈ g.NODES := List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self)
  have closed : t.dependencies = [] := by
    have diff : ((Formula.atom "A") == (Formula.atom "A" >> (Formula.atom "A" >> Formula.atom "A"))) = false := by
      apply beq_eq_false_iff_ne.mpr
      intro h
      cases h
    have rev : (((Formula.atom "A" >> (Formula.atom "A" >> Formula.atom "A"))) == (Formula.atom "A")) = false := by
      apply beq_eq_false_iff_ne.mpr
      intro h
      cases h
    simp [t,functionEliminationTree,DLDS.NaturalDeduction.Tree.dependencies,List.eraseDups,List.eraseDupsBy,List.eraseDupsBy.loop,diff,rev,bne]
  refine ⟨wf,closed,mem,?_,?_⟩
  · apply evaluate_subset_productions g (tree_valid t wf closed).1 tb _ v mem
    have leafSel : ProductionRows.Selected tb g z (.hyp [.plain]) :=
      ⟨List.mem_cons_of_mem _ List.mem_cons_self,rfl⟩
    have edgeMem : u.edge id v ∈ Graph.neighborhood.incoming v g := by
      apply mem_incoming_of_mem_edges_end_eq
      · apply List.mem_cons_of_mem
        apply List.mem_cons_of_mem
        apply List.mem_cons_of_mem
        change Deduction.edge z v 0 [a] ∈ [Deduction.edge z v 0 (normalizeDep [a])]
        rw [normalizeDep_singleton]
        exact List.mem_cons_self
      · rfl
    have chosen : ProductionRows.Selected tb g v (.intro a u []) := by
      refine ⟨List.mem_cons_self,?_⟩
      simp [ProductionRows.authorizedB,ProductionRows.typedB,ProductionFlow.Rule.inputs,
        ProductionFlow.Rule.seeds,u,v,z,a,functionEliminationVertex] at edgeMem ⊢
      exact edgeMem
    have leaf : ([a],[]) ∈ _root_.DLDS.Compression.Output.evaluate tb g 5 z := by
      apply (ProductionRows.mem_step_iff ..).mpr
      have memSeed : ProductionFlow.Seed.plain (ι := Vertex) ∈ [.plain] := List.mem_cons_self
      simpa [z] using ProductionRows.Local.hyp (prior := _root_.DLDS.Compression.Output.evaluate tb g 4) leafSel memSeed
    have used := ProductionRows.Local.intro (prior := _root_.DLDS.Compression.Output.evaluate tb g 5) chosen leaf
      (show ProductionFlow.cross u ([a],[]) = some [] by simp [ProductionFlow.cross,u,Routes.depSetEq_self,Routes.consume])
      (show [] ∈ ProductionFlow.continuations (u.colour == 0) [] [] from List.mem_cons_self)
    change ([],[]) ∈ ProductionRows.step tb g (_root_.DLDS.Compression.Output.evaluate tb g 5) v
    apply (ProductionRows.mem_step_iff ..).mpr
    simpa [depRemove,List.removeAll] using used
  · let p : ProductionFlow.Ports t := some (some none)
    change ([],[]) ∉ _root_.DLDS.Compression.Output.evaluate (ProductionRows.treeProductions t) g 6 (ProductionFlow.placement t 0 1 p)
    rw [ProductionRows.tree_port_routes t wf]
    have e₁ := ProductionFlow.evaluate_embedding (ProductionFlow.treeSpec inner) (ProductionFlow.treeSpec t)
      some (fun _ => rfl) (fun _ => rfl) 6 (some (ProductionFlow.rootPort body))
    have e₂ := ProductionFlow.evaluate_embedding (ProductionFlow.treeSpec body) (ProductionFlow.treeSpec inner)
      some (fun _ => rfl) (fun _ => rfl) 6 (ProductionFlow.rootPort body)
    rw [show p = some (some (ProductionFlow.rootPort body)) from rfl,e₁,e₂,
      ProductionFlow.tree_root_routes body (by simp [body,f,DLDS.NaturalDeduction.Tree.wellFormedB,DLDS.NaturalDeduction.Tree.conclusion]) 6 (by decide)]
    intro h
    have nil := congrArg Prod.fst (List.mem_singleton.mp h)
    have used : a ∈ normalizeDep body.dependencies := mem_normalizeDep.mpr (by simp [body,DLDS.NaturalDeduction.Tree.dependencies,f])
    change [] = normalizeDep body.dependencies at nil
    rw [←nil] at used
    contradiction

/-- A closed tree supplies a labeled graph-valid root for the graph-determined productions. -/
theorem encoded_tree_valid (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true)
    (closed : t.dependencies = []) :
    Valid (ndTreeToGraph t) ∧ ∃ v, RootAt (ndTreeToGraph t) v ∧ v.FORMULA = t.conclusion :=
  ⟨tree_valid t wf closed,(encoded_tree_valid_with t wf closed).2⟩


end DLDS.Flow
