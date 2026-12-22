import DLDS.Flow.Routes.ProductionFlowTree
import DLDS.Flow.Routes.ProductionRows
import DLDS.NaturalDeduction.RouteTrees

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Flow.ProductionRows
set_option maxHeartbeats 3000000

def project (s : Spec ι) (loc : ι → Vertex) (ps : List ι) : ProductionEntries :=
  ps.map fun p => (loc p, (s.rule p).map loc)


theorem reference_step_setEq (s : Spec ι) (left right : ι → List _root_.DLDS.Flow.Routes.Route)
    (agree : ∀ p r, r ∈ left p ↔ r ∈ right p) (p : ι) (r : _root_.DLDS.Flow.Routes.Route) :
    r ∈ DLDS.Flow.ProductionFlow.step s left p ↔ r ∈ DLDS.Flow.ProductionFlow.step s right p := by
  unfold DLDS.Flow.ProductionFlow.step
  cases s.rule p <;> simp only [List.mem_flatMap] <;> simp_rw [agree]

theorem mapped_step (s : Spec ι) (loc : ι → Vertex)
    (forms : ∀ p, (loc p).FORMULA = s.formula p)
    (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (p : ι) :
    DLDS.Flow.ProductionFlow.step (spec ((s.rule p).map loc)) prior (loc p) =
      DLDS.Flow.ProductionFlow.step s (prior ∘ loc) p := by
  unfold DLDS.Flow.ProductionFlow.step
  cases h : s.rule p <;>
    simp [spec, h, Rule.map, Use.map, forms, cross, continuations,
      List.map_map, Function.comp_def]

theorem projected_step (s : Spec ι) (loc : ι → Vertex) (ps : List ι)
    (injective : Function.Injective loc) (forms : ∀ p, (loc p).FORMULA = s.formula p)
    (d : Graph) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (p : ι) (listed : p ∈ ps)
    (permitted : authorizedB d (loc p) ((s.rule p).map loc) = true) (r : _root_.DLDS.Flow.Routes.Route) :
    r ∈ step (project s loc ps) d prior (loc p) ↔
      r ∈ DLDS.Flow.ProductionFlow.step s (prior ∘ loc) p := by
  simp only [step, project, List.mem_eraseDups, List.mem_flatMap, List.mem_map]
  constructor
  · rintro ⟨_, ⟨q, hq, rfl⟩, produced⟩
    dsimp only at produced
    split at produced
    · rename_i same
      have eq := injective (beq_iff_eq.mp same)
      subst q
      simpa only [contribution, permitted, if_true, mapped_step s loc forms] using produced
    · contradiction
  · intro produced
    refine ⟨_, ⟨p, listed, rfl⟩, ?_⟩
    simpa only [beq_self_eq_true, if_true, contribution, permitted, mapped_step s loc forms] using produced

theorem projected_evaluate (s : Spec ι) (loc : ι → Vertex) (ps : List ι)
    (complete : ∀ p, p ∈ ps) (injective : Function.Injective loc)
    (forms : ∀ p, (loc p).FORMULA = s.formula p) (d : Graph)
    (permitted : ∀ p, authorizedB d (loc p) ((s.rule p).map loc) = true) :
    ∀ fuel p r, r ∈ evaluate (project s loc ps) d fuel (loc p) ↔
      r ∈ DLDS.Flow.ProductionFlow.evaluate s fuel p := by
  intro fuel
  induction fuel with
  | zero => intro p r; rfl
  | succ n ih =>
      intro p r
      change r ∈ step (project s loc ps) d (evaluate (project s loc ps) d n) (loc p) ↔ _
      rw [projected_step s loc ps injective forms d _ p (complete p) (permitted p)]
      exact reference_step_setEq s _ _ ih p r

theorem tree_placement_injective (t : DLDS.NaturalDeduction.Tree) (level next : Nat) :
    Function.Injective (placement t level next) := by
  have nd : ((ports t).map (placement t level next)).Nodup := by
    rw [placement_nodes]
    exact encodeNDTreeAt_nodes_nodup t level next
  intro p q same
  exact List.inj_on_of_nodup_map nd (ports_complete t p) (ports_complete t q) same

theorem tree_hyp_flag (t : DLDS.NaturalDeduction.Tree) (level next : Nat) (p : Ports t) :
    match (treeSpec t).rule p with
    | .hyp _ => (placement t level next p).HYPOTHESIS = true
    | _ => True := by
  induction t generalizing level next with
  | hyp a => rfl
  | intro a b t ih =>
      cases p with
      | none => trivial
      | some p =>
          have sub := ih (level+1) (next+1) p
          cases h : (treeSpec t).rule p <;> simpa [treeSpec, placement, Rule.map, h] using sub
  | elim a b t u iht ihu =>
      cases p with
      | none => trivial
      | some p => cases p with
          | inl p =>
              have sub := iht (level+1) (next+1) p
              cases h : (treeSpec t).rule p <;> simpa [treeSpec, placement, Rule.map, h] using sub
          | inr p =>
              have sub := ihu (level+1) (encodeNDTreeAt t (level+1) (next+1)).next p
              cases h : (treeSpec u).rule p <;> simpa [treeSpec, placement, Rule.map, h] using sub

theorem tree_authorized (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true) (p : Ports t) :
    authorizedB (ndTreeToGraph t) (placement t 0 1 p)
      (((treeSpec t).rule p).map (placement t 0 1)) = true := by
  have realization := tree_realizes t wf
  have typed := tree_typed t wf p
  have source := tree_hyp_flag t 0 1 p
  unfold authorizedB
  simp only [Bool.and_eq_true]
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · cases h : (treeSpec t).rule p <;>
      simp_all [WellTyped, Rule.map, Use.map, typedB, placement_formula]
  · rw [inputs_map, List.all_map, List.all_eq_true]
    intro u member
    apply decide_eq_true
    rw [edge_map (placement t 0 1) (placement t 0 1) id (fun _ => rfl)]
    have edgeMember := realization.uses p u member
    exact mem_incoming_of_mem_edges_end_eq _ _ edgeMember rfl
  · rw [seeds_map, List.all_map, List.all_eq_true]
    intro seed member
    rw [tree_seeds_plain t p seed member]
    rfl

/-- Builds the production list for the graph encoding of a natural-deduction tree. -/
def treeProductions (t : DLDS.NaturalDeduction.Tree) : ProductionEntries := project (treeSpec t) (placement t 0 1) (ports t)

theorem tree_port_routes (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true)
    (fuel : Nat) (p : Ports t) (r : _root_.DLDS.Flow.Routes.Route) :
    r ∈ evaluate (treeProductions t) (ndTreeToGraph t) fuel (placement t 0 1 p) ↔
      r ∈ DLDS.Flow.ProductionFlow.evaluate (treeSpec t) fuel p :=
  projected_evaluate (treeSpec t) (placement t 0 1) (ports t) (ports_complete t)
    (tree_placement_injective t 0 1) (placement_formula t 0 1) (ndTreeToGraph t)
    (tree_authorized t wf) fuel p r


theorem tree_valid (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true)
    (closed : t.dependencies = []) : Valid (treeProductions t) (ndTreeToGraph t) := by
  have accepted := DLDS.Flow.ValidOnGraph.tree_accepted t wf closed
  refine ⟨accepted.1, accepted.2.1, (DLDS.Flow.Kernel.rootsB_iff _ _).mpr ?_⟩
  intro root listed terminal
  have eq := (ndTreeToGraph_uniqueRoot t).2 root listed (List.isEmpty_iff.mp terminal)
  subst root
  have enough : t.height < stdFuel (ndTreeToGraph t) := by
    have bound := DLDS.Flow.Semantic.BranchingGrid.NDTree.height_le_nodeCount t
    change t.height < (ndTreeToGraph t).NODES.length + 1
    rw [show (ndTreeToGraph t).NODES.length = t.nodeCount from encodeNDTreeAt_nodes_length t 0 1]
    omega
  have routes : ∀ r, r ∈ evaluate (treeProductions t) (ndTreeToGraph t)
      (stdFuel (ndTreeToGraph t)) (encodeNDTreeAt t 0 1).root ↔ r = ([], []) := by
    intro r
    rw [← placement_root, tree_port_routes t wf, tree_root_routes t wf _ enough]
    simp [closed, normalizeDep_nil]
  constructor
  · exact List.ne_nil_of_mem ((routes ([], [])).mpr rfl)
  · intro r member
    rw [(routes r).mp member]
    exact ⟨rfl, rfl⟩

theorem tree_existing_certificate (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true)
    (closed : t.dependencies = []) :
    check (treeProductions t) (ndTreeToGraph t)
      (DLDS.Flow.Certificate.generateFor (kernel (treeProductions t)) (ndTreeToGraph t)) = true :=
  generated_checked _ _ (tree_valid t wf closed)

end DLDS.Flow.ProductionRows
