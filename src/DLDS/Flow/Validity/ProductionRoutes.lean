import DLDS.Flow.Validity.RootConsequences

namespace DLDS.Flow
open ProductionFlow ProductionRows DerivedProductions Routes
set_option autoImplicit false

private theorem graph_seed_bound {g : Graph} {v : Vertex} {s : Seed Vertex}
    (h : s ∈ seedsAt g v) : seedBoundB g v s = true := by
  rcases List.mem_cons.mp (List.mem_eraseDups.mp h) with rfl | other
  · rfl
  · obtain ⟨a,ha,rfl⟩ := List.mem_map.mp other
    obtain ⟨member,e⟩ := List.mem_filter.mp ha
    have eq := beq_iff_eq.mp e
    subst v
    exact List.contains_iff_mem.mpr (by cases a;exact member)

/-- The seed list for a derived graph production contains precisely the addressed graph seeds. -/
private def derivedSeeds (g : Graph) (v : Vertex) : List (Seed Vertex) :=
  (seedsAt g v).filter (· != .plain)

private def saturated (g : Graph) (v : Vertex) (p : Production) : Production :=
  match p with
  | .hyp _ => .hyp (seedsAt g v)
  | .intro a u _ => .intro a u (derivedSeeds g v)
  | .elim u z _ => .elim u z (derivedSeeds g v)

private theorem saturated_selected {tb : _root_.DLDS.Flow.ProductionList} {g : Graph} {v : Vertex} {p : Production}
    (listed : v ∈ g.NODES) (sel : ProductionRows.Selected tb g v p) :
    ProductionRows.Selected (productions g) g v (saturated g v p) := by
  have old := sel.2
  simp only [authorizedB,Bool.and_eq_true] at old
  have inputs := List.all_eq_true.mp old.1.2
  have all : (seedsAt g v).all (seedBoundB g v) = true := List.all_eq_true.mpr fun _ h => graph_seed_bound h
  have addressed : (derivedSeeds g v).all (seedBoundB g v) = true :=
    List.all_eq_true.mpr fun _ h => graph_seed_bound (List.mem_filter.mp h).1
  have ok : authorizedB g v (saturated g v p) = true := by
    cases p <;> simp_all [authorizedB,saturated,typedB,Rule.inputs,Rule.seeds]
  refine ⟨List.mem_filter.mpr ⟨List.mem_eraseDups.mpr (List.mem_flatMap.mpr ⟨v,listed,?_⟩),ok⟩,ok⟩
  cases p with
  | hyp ss => simp [saturated,entriesAt]
  | intro a u ss =>
    have inc := of_decide_eq_true (inputs u (by simp [Rule.inputs]))
    have form : v.FORMULA = a >> u.port.FORMULA := beq_iff_eq.mp old.1.1
    have one : Rule.intro a u [] ∈ introductionRules v (u.edge id v) := by
      simp [introductionRules,form,Use.edge,portOf]
    have member := List.mem_flatMap.mpr ⟨_,inc,one⟩
    apply List.mem_map.mpr
    exact ⟨_,List.mem_cons.mpr (.inr (List.mem_map.mpr ⟨_,List.mem_append_left _ member,rfl⟩)),rfl⟩
  | elim u z ss =>
    have hi := of_decide_eq_true (inputs u (by simp [Rule.inputs]))
    have hj := of_decide_eq_true (inputs z (by simp [Rule.inputs]))
    apply List.mem_map.mpr
    exact ⟨_,List.mem_cons.mpr (.inr (List.mem_map.mpr ⟨_,List.mem_append_right _
      (List.mem_flatMap.mpr ⟨_,hi,List.mem_map.mpr ⟨_,hj,rfl⟩⟩),rfl⟩)),rfl⟩

private theorem seed_in_deduction {tb : _root_.DLDS.Flow.ProductionList} {g : Graph} {v : Vertex} {p : Production}
    (sel : ProductionRows.Selected tb g v p) {s : Seed Vertex} (hs : s ∈ p.seeds) :
    s ∈ seedsAt g v :=
  List.mem_eraseDups.mpr (Export.pool_mem _ _ _ (List.all_eq_true.mp
    (Bool.and_eq_true_iff.mp sel.2).2 s hs))

private theorem saturated_continuation {tb : _root_.DLDS.Flow.ProductionList} {g : Graph} {v : Vertex} {p : Production}
    (sel : ProductionRows.Selected tb g v p) (z : Bool) (tail : ColourPath) :
    continuations z tail p.seeds ⊆ continuations z tail (derivedSeeds g v) := by
  intro w hw
  unfold continuations at *
  rcases List.mem_cons.mp hw with rfl | extra
  · exact List.mem_cons_self
  · split at extra
    · rename_i yes
      rw [if_pos yes]
      obtain ⟨s,hs,rfl⟩ := List.mem_map.mp extra
      cases s with
      | plain =>
        have emp := List.isEmpty_iff.mp (Bool.and_eq_true_iff.mp yes).2
        subst tail
        exact List.mem_cons_self
      | addressed a word =>
        exact List.mem_cons_of_mem _ (List.mem_map.mpr ⟨_,List.mem_filter.mpr ⟨seed_in_deduction sel hs,rfl⟩,rfl⟩)
    · contradiction

/-- Even when the seed lists differ, the graph table contains every route produced by any table at a listed vertex of a well-formed graph. -/
theorem evaluate_subset_productions (g : Graph) (wf : WellFormed g) (productionList : _root_.DLDS.Flow.ProductionList) (fuel : Nat)
    (v : Vertex) (listed : v ∈ g.NODES) : _root_.DLDS.Compression.Output.evaluate productionList g fuel v ⊆ _root_.DLDS.Compression.Output.evaluate (productions g) g fuel v := by
  induction fuel generalizing v with
  | zero => exact List.Subset.refl _
  | succ n ih =>
    intro r hr
    apply (ProductionRows.mem_step_iff (productions g) g _ v r).mpr
    cases (ProductionRows.mem_step_iff productionList g (_root_.DLDS.Compression.Output.evaluate productionList g n) v r).mp hr with
    | hyp sel hs => exact .hyp (saturated_selected listed sel) (seed_in_deduction sel hs)
    | intro sel input crossing word =>
      have pr := selected_pred sel (by apply List.mem_cons_self)
      exact .intro (saturated_selected listed sel) (ih _ (predecessor_props g wf pr).1 input) crossing
        (saturated_continuation sel _ _ word)
    | elim sel left right cm cn word =>
      have pm := selected_pred sel (by apply List.mem_cons_self)
      have pn := selected_pred sel (by apply List.mem_cons_of_mem;apply List.mem_cons_self)
      exact .elim (saturated_selected listed sel) (ih _ (predecessor_props g wf pm).1 left)
        (ih _ (predecessor_props g wf pn).1 right) cm cn (saturated_continuation sel _ _ word)

/-- Given any validating table, graph validity requires exactly discharge of every full-table terminal route. -/
theorem valid_iff_full_roots_closed {g : Graph} {productionList : _root_.DLDS.Flow.ProductionList} (valid : _root_.DLDS.Flow.ValidWith productionList g) :
    Valid g ↔ ∀ v ∈ g.NODES, (Graph.neighborhood.outgoing v g).isEmpty = true →
      ∀ r ∈ _root_.DLDS.Compression.Output.evaluate (productions g) g (stdFuel g) v, r.1 = [] ∧ r.2 = [] := by
  constructor
  · exact fun h v hv term => ((Kernel.rootsB_iff ..).mp h.2.2 v hv term).2
  · intro all
    refine ⟨valid.1,valid.2.1,(Kernel.rootsB_iff ..).mpr ?_⟩
    intro v hv term
    obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ (((Kernel.rootsB_iff ..).mp valid.2.2 v hv term).1)
    exact ⟨List.ne_nil_of_mem (evaluate_subset_productions g valid.1 productionList _ v hv hr),all v hv term⟩


end DLDS.Flow

