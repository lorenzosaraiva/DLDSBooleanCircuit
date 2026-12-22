import DLDS.Flow.Validity.RootConsequences

namespace DLDS.Flow
open ProductionFlow ProductionRows Routes Semantic GridCertificateSoundness FlowBranchingGridBridge
open DLDS.Compression.HorizontalCompressionInput DLDS.Compression.CoherentQuotient
open DerivedProductions
set_option autoImplicit false

private theorem plain_entry {g : Graph} {v : Vertex} {p : Production}
    (listed : v ∈ g.NODES) (paths : g.PATHS = []) (plain : PlainRules p)
    (auth : authorizedB g v p = true) : (v,p) ∈ productions g := by
  apply List.mem_filter.mpr
  refine ⟨List.mem_eraseDups.mpr (List.mem_flatMap.mpr ⟨v,listed,?_⟩),auth⟩
  have seed : seedsAt g v = [.plain] := by
    simp [seedsAt,Export.pool,paths]; rfl
  have typed := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp auth).1).1
  have inputs := List.all_eq_true.mp (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp auth).1).2
  cases p with
  | hyp ss =>
    change ss = [.plain] at plain
    subst ss
    simp [entriesAt,seed]
  | intro a u ss =>
    change ss = [] at plain
    subst ss
    have inc := of_decide_eq_true (inputs u (by simp [Rule.inputs]))
    have form : v.FORMULA = a >> u.port.FORMULA := beq_iff_eq.mp typed
    have one : Rule.intro a u [] ∈ introductionRules v (u.edge id v) := by
      simp [introductionRules,form,Use.edge,portOf]
    have member := List.mem_flatMap.mpr ⟨_,inc,one⟩
    apply List.mem_map.mpr
    refine ⟨_,List.mem_cons.mpr (.inr (List.mem_map.mpr ⟨_,List.mem_append_left _ member,?_⟩)),rfl⟩
    simp [seed,Export.withSeeds]
  | elim u z ss =>
    change ss = [] at plain
    subst ss
    have hi := of_decide_eq_true (inputs u (by simp [Rule.inputs]))
    have hj := of_decide_eq_true (inputs z (by simp [Rule.inputs]))
    apply List.mem_map.mpr
    refine ⟨_,List.mem_cons.mpr (.inr (List.mem_map.mpr ⟨_,List.mem_append_right _
      (List.mem_flatMap.mpr ⟨_,hi,List.mem_map.mpr ⟨_,hj,rfl⟩⟩),?_⟩)),rfl⟩
    simp [seed,Export.withSeeds,Use.edge,portOf]

/-- Every production in the encoded tree occurs verbatim in the graph-determined table. -/
theorem treeProductions_subset_productions (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true) :
    treeProductions t ⊆ productions (ndTreeToGraph t) := by
  intro e he
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp he
  exact plain_entry ((tree_realizes t wf).nodes p) rfl (plain_map _ _ (tree_plain t p)) (tree_authorized t wf p)

private theorem selected_typed {tb : _root_.DLDS.Flow.ProductionList} {g : Graph} {v : Vertex} {p : Production}
    (h : ProductionRows.Selected tb g v p) : typedB v p = true :=
  (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp h.2).1).1

/-- Authorized routes on an encoded subtree can only use dependencies from that subtree. -/
theorem encoded_route_dependencies (tb : _root_.DLDS.Flow.ProductionList) (g : Graph) (t : DLDS.NaturalDeduction.Tree)
    (l k fuel : Nat)
    (inc : ∀ x ∈ (encodeNDTreeAt t l k).nodes, Graph.neighborhood.incoming x g =
      Graph.neighborhood.incoming x (encodedGraphAt t l k)) :
    ∀ r ∈ _root_.DLDS.Compression.Output.evaluate tb g fuel (encodeNDTreeAt t l k).root, r.1 ⊆ normalizeDep t.dependencies := by
  induction t generalizing l k fuel with
  | hyp a =>
    intro r hr
    cases fuel with
    | zero => contradiction
    | succ n =>
      let v := (encodeNDTreeAt (.hyp a) l k).root
      have preds : predsOf g v = [] := by rw [predsOf_eq,inc v (encodeNDTreeAt_root_mem_nodes ..)]; rfl
      change r ∈ ProductionRows.step tb g (_root_.DLDS.Compression.Output.evaluate tb g n) v at hr
      cases (ProductionRows.mem_step_iff tb g _ v r).mp hr with
      | hyp sel seed => exact List.Subset.refl _
      | intro sel _ _ _ =>
        have h := selected_pred sel (by apply List.mem_cons_self); rw [preds] at h; contradiction
      | elim sel _ _ _ _ _ =>
        have h := selected_pred sel (u := _) (by apply List.mem_cons_self); rw [preds] at h; contradiction
  | intro a b t ih =>
    intro r hr
    cases fuel with
    | zero => contradiction
    | succ n =>
      let v := (encodeNDTreeAt (.intro a b t) l k).root
      let child := (encodeNDTreeAt t (l+1) (k+1)).root
      have pr : predsOf g v = [child] := by
        rw [predsOf_eq,inc v (encodeNDTreeAt_root_mem_nodes ..),← predsOf_eq]
        exact encoded_intro_root_preds .. 
      have bound := ih (l+1) (k+1) n (fun x hx => (inc x (List.mem_cons_of_mem _ hx)).trans
        (encodeNDTreeAt_intro_child_incoming a b t l k hx))
      rw [normalize_dependencies_intro]
      change r ∈ ProductionRows.step tb g (_root_.DLDS.Compression.Output.evaluate tb g n) v at hr
      cases (ProductionRows.mem_step_iff tb g _ v r).mp hr with
      | hyp sel _ => exact False.elim (Bool.false_ne_true (selected_typed sel))
      | intro sel input _ _ =>
        have hp := selected_pred sel (by apply List.mem_cons_self)
        rw [pr,List.mem_singleton] at hp
        rw [hp] at input
        have eq := beq_iff_eq.mp (selected_typed sel)
        change Formula.implication a b = Formula.implication _ _ at eq
        intro f hf
        exact _root_.DLDS.Flow.Routes.mem_depRemove.mpr ⟨bound _ input (_root_.DLDS.Flow.Routes.mem_depRemove.mp hf).1,
          by rw [Formula.implication.inj eq |>.1]; exact (_root_.DLDS.Flow.Routes.mem_depRemove.mp hf).2⟩
      | elim sel _ _ _ _ _ =>
        have h₁ := selected_pred sel (by apply List.mem_cons_self)
        have h₂ := selected_pred sel (by apply List.mem_cons_of_mem; apply List.mem_cons_self)
        rw [pr,List.mem_singleton] at h₁ h₂
        have bad := beq_iff_eq.mp (selected_typed sel)
        change Vertex.FORMULA _ = Formula.implication (Vertex.FORMULA _) _ at bad
        rw [h₁,h₂] at bad
        exact False.elim (formula_ne_implication_self _ _ bad)
  | elim a b s t ihs iht =>
    intro r hr
    cases fuel with
    | zero => contradiction
    | succ n =>
      let v := (encodeNDTreeAt (.elim a b s t) l k).root
      let u := (encodeNDTreeAt s (l+1) (k+1)).root
      let z := (encodeNDTreeAt t (l+1) (encodeNDTreeAt s (l+1) (k+1)).next).root
      have pr : predsOf g v = [u,z] := by
        rw [predsOf_eq,inc v (encodeNDTreeAt_root_mem_nodes ..),← predsOf_eq]
        exact encoded_elim_root_preds ..
      have hs := ihs (l+1) (k+1) n (fun x hx =>
        (inc x (List.mem_cons_of_mem _ (List.mem_append_left _ hx))).trans
          (encodeNDTreeAt_elim_major_incoming a b s t l k hx))
      have ht := iht (l+1) (encodeNDTreeAt s (l+1) (k+1)).next n (fun x hx =>
        (inc x (List.mem_cons_of_mem _ (List.mem_append_right _ hx))).trans
          (encodeNDTreeAt_elim_minor_incoming a b s t l k hx))
      rw [normalize_dependencies_elim]
      have prior (x : Vertex) (hx : x ∈ predsOf g v) (q : Route) (hq : q ∈ _root_.DLDS.Compression.Output.evaluate tb g n x) :
          q.1 ⊆ mergeDependencies (normalizeDep t.dependencies) (normalizeDep s.dependencies) := by
        rw [pr] at hx
        rcases List.mem_cons.mp hx with rfl | hz
        · exact fun f hf => _root_.DLDS.Flow.Routes.mem_mergeDependencies.mpr (.inr (hs _ hq hf))
        · obtain rfl := List.mem_singleton.mp hz
          exact fun f hf => _root_.DLDS.Flow.Routes.mem_mergeDependencies.mpr (.inl (ht _ hq hf))
      change r ∈ ProductionRows.step tb g (_root_.DLDS.Compression.Output.evaluate tb g n) v at hr
      cases (ProductionRows.mem_step_iff tb g _ v r).mp hr with
      | hyp sel _ => exact False.elim (Bool.false_ne_true (selected_typed sel))
      | intro sel input _ _ =>
        exact fun f hf => prior _ (selected_pred sel (by simp [Rule.inputs])) _ input (_root_.DLDS.Flow.Routes.mem_depRemove.mp hf).1
      | elim sel left right _ _ _ =>
        intro f hf
        rcases _root_.DLDS.Flow.Routes.mem_mergeDependencies.mp hf with h | h
        · exact prior _ (selected_pred sel (by simp [Rule.inputs])) _ right h
        · exact prior _ (selected_pred sel (by simp [Rule.inputs])) _ left h

/-- A closed, well-formed tree has a valid graph encoding under the graph-determined table. -/
theorem tree_valid (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true)
    (closed : t.dependencies = []) : Valid (ndTreeToGraph t) := by
  let g := ndTreeToGraph t
  have old := (encoded_tree_valid_with t wf closed).1
  refine ⟨old.1,old.2.1,(Kernel.rootsB_iff ..).mpr ?_⟩
  intro v hv term
  obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ (((Kernel.rootsB_iff ..).mp old.2.2 v hv term).1)
  refine ⟨List.ne_nil_of_mem (evaluate_mono_productionList (treeProductions_subset_productions t wf) _ _ _ hr),?_⟩
  intro q hq
  have eq := (ndTreeToGraph_uniqueRoot t).2 v hv (List.isEmpty_iff.mp term)
  subst v
  have sub := encoded_route_dependencies (productions g) g t 0 1 _ (fun _ _ => rfl) q hq
  have word := (ProductionRows.evaluate_basis_represented (productions g) g _ _ q hq).2.2
  change q.2 = [] ∨ ∃ a ∈ ([] : List Ancestral), _ at word
  simp at word
  rw [closed,normalizeDep_nil] at sub
  exact ⟨List.eq_nil_iff_forall_not_mem.mpr (fun f hf => List.not_mem_nil (sub hf)),word⟩

end DLDS.Flow

