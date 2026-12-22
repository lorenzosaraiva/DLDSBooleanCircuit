import DLDS.Compression.SharingFamily.Uniform.Coverage.SourceMaps

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.HorizontalCompressionInput DLDS.Flow.GridCertificateSoundness
open DLDS.Compression.SharingDependencyCoherence
open DLDS.Flow.FlowBranchingGridBridge
namespace DLDS.Compression.Ancestry.Uniform

def Labels (k : Nat) (d : Graph) : Prop := ∀ e∈d.EDGES,e.DEPENDENCY=[] ∨ e.DEPENDENCY=Γ k e.START

theorem good_dependencies (t : DLDS.NaturalDeduction.Tree) (l : Nat) (g : Nat → Formula → Dep) (good : Good t l g) :
    _root_.DLDS.Flow.normalizeDep t.dependencies=g l t.conclusion := by
  induction t generalizing l with
  | hyp a => exact good
  | intro a b t ih =>
    rw [normalize_dependencies_intro,ih (l+1) good.2]
    exact good.1
  | elim a b t r iht ihr =>
    rw [normalize_dependencies_elim,iht (l+1) good.2.1,ihr (l+1) good.2.2]
    exact good.1

theorem good_edge_labels (t : DLDS.NaturalDeduction.Tree) (l next : Nat) (g : Nat → Formula → Dep) (good : Good t l g) :
    ∀ e∈(encodeNDTreeAt t l next).edges,e.DEPENDENCY=g e.START.LEVEL e.START.FORMULA := by
  induction t generalizing l next with
  | hyp a => simp [encodeNDTreeAt]
  | intro a b t ih =>
    intro e he
    simp only [encodeNDTreeAt,List.mem_cons] at he
    rcases he with rfl|prior
    · simpa only [encodeNDTreeAt_root_level,encodeNDTreeAt_root_formula] using good_dependencies t (l+1) g good.2
    · exact ih (l+1) (next+1) good.2 e prior
  | elim a b t r iht ihr =>
    intro e he
    simp only [encodeNDTreeAt,List.mem_cons,List.mem_append] at he
    rcases he with rfl|rfl|prior|prior
    · simpa only [encodeNDTreeAt_root_level,encodeNDTreeAt_root_formula] using good_dependencies t (l+1) g good.2.1
    · simpa only [encodeNDTreeAt_root_level,encodeNDTreeAt_root_formula] using good_dependencies r (l+1) g good.2.2
    · exact iht (l+1) (next+1) good.2.1 e prior
    · exact ihr (l+1) _ good.2.2 e prior

theorem deduction_labels (k : Nat) (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (before : Labels k s.graph) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) : Labels k (deduction s u v p).graph := by
  have pair := DLDS.Flow.Fusion.matched_pair _ _ _ _ matched
  have mapping := deduction_collapse s u v p matched
  intro e he
  obtain ⟨prior,ho,rfl⟩ := mapping.edges e he
  change (if p.edgeCase && (prior.START==u || prior.START==v) then [] else prior.DEPENDENCY)=[] ∨
    (if p.edgeCase && (prior.START==u || prior.START==v) then [] else prior.DEPENDENCY)=Γ k (location u v prior.START)
  rw [DLDS.Compression.Fan.location_assignment k u v pair.2.1 pair.2.2.2]
  split
  · exact Or.inl rfl
  · exact before prior ho

theorem fan_labels (k : Nat) (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (sameLevel : u.LEVEL=v.LEVEL) (sameFormula : u.FORMULA=v.FORMULA) (different : u≠v)
    (before : Labels k s.graph) (matched : DLDS.Compression.Fan.plan s u v=.ok p) : Labels k (DLDS.Compression.Fan.applyPlan s u v p).graph := by
  have presentation := DLDS.Compression.Fan.plan_presentation s u v p matched
  have mapping := fan_collapse s u v p different sameFormula matched
  have freshEdge : p.freshUse∈s.graph.EDGES ∧ p.freshUse.START=v := by
    apply (DLDS.Compression.Fan.outgoing_member _ _ _).mp
    rw [presentation.fresh]; simp
  have label : p.label=[] ∨ p.label=Γ k v := by
    rw [presentation.label]
    cases hc : p.common with
    | nil => simpa only [freshEdge.2] using before p.freshUse freshEdge.1
    | cons common rest =>
      have prior : common∈p.priorUses := (List.mem_filter.mp (presentation.groups ▸ (show common∈p.common by rw [hc]; simp))).1
      rw [presentation.prior] at prior
      have priorEdge := (DLDS.Compression.Fan.outgoing_member _ _ _).mp prior
      have gamma := identification_compatible k u v sameLevel sameFormula
      simpa only [priorEdge.2,gamma] using before common priorEdge.1
  intro e he
  obtain ⟨prior,ho,rfl⟩ := mapping.edges e he
  rw [mapping.start,DLDS.Compression.Fan.location_assignment k u v sameLevel sameFormula]
  by_cases eq : prior=p.freshUse
  · subst prior
    simpa [DLDS.Compression.SharingFamily.Preservation.fanEdge,freshEdge.2] using label
  · simpa [DLDS.Compression.SharingFamily.Preservation.fanEdge,eq,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction] using before prior ho

theorem recolour_labels (k : Nat) (s : State) (selected : Deduction) (before : Labels k s.graph) :
    Labels k (DLDS.Compression.JointRecolour.apply s selected).graph := by
  intro e he
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp he)
  by_cases eq : prior=selected
  · simp [DLDS.Compression.JointRecolour.edgeMap,eq]
  · simpa [DLDS.Compression.JointRecolour.edgeMap,eq] using before prior ho

theorem joint_labels (k : Nat) (s : State) (u v : Vertex) (z : State)
    (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA) (different : u≠v)
    (before : Labels k s.graph) (chosen : joint s u v=some z) : Labels k z.graph := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error message => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact recolour_labels k _ _ (fan_labels k s u v p lev form different before hp)

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_next_labels {k s u v name z} (before : Labels k s.graph)
    (member : (u,v)∈pending .mue s.graph) (chosen : next .mue s u v=some (name,z)) : Labels k z.graph := by
  have pair := pending_pair .mue s.graph u v member
  simp only [next] at chosen
  split at chosen
  · rename_i p hp
    split at chosen
    · cases chosen; exact deduction_labels k s u v p before hp
    · contradiction
  · cases h : joint s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact joint_labels k s u v out pair.2.2.2.1 pair.2.2.2.2 pair.2.2.1 before h

theorem mue_action_labels {k s u v rest} (before : Labels k s.graph)
    (head : pending .mue s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action .mue s u v=some a) : Labels k a.next.graph := by
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mue_next_labels before (by rw [head]; simp) h
    · contradiction

theorem mue_trace_labels {k s z} (trace : Trace .mue s z) (before : Labels k s.graph) : Labels k z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih => exact ih (mue_action_labels before head a chosen)

theorem initial_labels (k : Nat) : Labels k (initial k).graph := by
  intro e he
  exact Or.inr (good_edge_labels (DLDS.Size.SharingFamily.tree k) 0 1 _ (prefix_good k _) e he)

end DLDS.Compression.Ancestry.AncestrySchedule
