import DLDS.Flow.Receiver.CombinedRoutesVerification


open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.Certificate DLDS.Flow.FlowBranchingGridBridge
namespace DLDS.Size.Witness

def check (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (c : _root_.DLDS.Flow.Certificate) : Bool :=
  _root_.DLDS.Flow.Certificate.formedB d c && _root_.DLDS.Flow.wellFormedB d &&
    (d.NODES.all fun v => (_root_.DLDS.Flow.Certificate.row c v).all fun r =>
      (DLDS.Compression.Output.step productionList d (_root_.DLDS.Flow.Certificate.row c) v).contains r) &&
    _root_.DLDS.Flow.Certificate.rootsClosedB d c

def checkGoal (goal : Formula) (p : DLDS.ReceiverPackage) : Bool :=
  check p.productionList p.graph p.certificate && DLDS.hasGoal goal p.graph

def verifyGoal (goal : Formula) (bits : DLDS.Bits) : Bool :=
  match DLDS.Encoding.decode bits with
  | none => false
  | some p => checkGoal goal p

def Justified (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (c : _root_.DLDS.Flow.Certificate) : Prop :=
  _root_.DLDS.Flow.Certificate.Formed d c ∧ _root_.DLDS.Flow.WellFormed d ∧
    (∀ v ∈ d.NODES, _root_.DLDS.Flow.Certificate.row c v ⊆ DLDS.Compression.Output.step productionList d (_root_.DLDS.Flow.Certificate.row c) v) ∧
    _root_.DLDS.Flow.Certificate.RootsClosed d c

theorem check_iff (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (c : _root_.DLDS.Flow.Certificate) :
    check productionList d c = true ↔ Justified productionList d c := by
  simp only [check,Justified,Bool.and_eq_true,expandedCompleteProfileB_iff,
    _root_.DLDS.Flow.WellFormed,List.all_eq_true,List.contains_iff_mem,universalRootDischargeProfileB_iff]
  tauto


theorem step_mono_predecessors (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph)
    (a b : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex)
    (sub : ∀ u ∈ predsOf d v, a u ⊆ b u) :
    DLDS.Compression.Output.step productionList d a v ⊆ DLDS.Compression.Output.step productionList d b v := by
  let middle := fun u => if u ∈ predsOf d v then b u else a u
  have inc : ∀ u, a u ⊆ middle u := by
    intro u
    dsimp [middle]
    split
    · exact sub u ‹_›
    · exact List.Subset.refl _
  have same := DLDS.Flow.ProductionRows.step_congr productionList d v middle b
    (fun u hu => by dsimp only [middle]; exact if_pos hu)
  have result := _root_.DLDS.Compression.Output.prior_mono productionList d a middle inc v
  change DLDS.Flow.ProductionRows.step productionList d a v ⊆ DLDS.Flow.ProductionRows.step productionList d middle v at result
  rw [same] at result
  exact result

theorem local_subset_evaluate (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph)
    (rows : Vertex → List _root_.DLDS.Flow.Routes.Route) (domain : _root_.DLDS.Flow.WellFormed d)
    (justified : ∀ v ∈ d.NODES, rows v ⊆ DLDS.Compression.Output.step productionList d rows v) :
    ∀ fuel v, v ∈ d.NODES → countAbove d v < fuel →
      rows v ⊆ DLDS.Compression.Output.evaluate productionList d fuel v := by
  intro fuel
  induction fuel with
  | zero => intro v hv bound; omega
  | succ fuel ih =>
    intro v hv bound
    apply List.Subset.trans (justified v hv)
    apply step_mono_predecessors
    intro u hu
    obtain ⟨listed,level⟩ := DLDS.Flow.predecessor_props d domain hu
    have smaller := countAbove_lt_of_level_succ d listed level
    exact ih u listed (by omega)

theorem stored_subset_evaluate (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (accepted : check productionList d c = true) (v : Vertex) (listed : v ∈ d.NODES) :
    _root_.DLDS.Flow.Certificate.row c v ⊆ DLDS.Compression.Output.evaluate productionList d (stdFuel d) v := by
  have pass := (check_iff productionList d c).mp accepted
  exact local_subset_evaluate productionList d (_root_.DLDS.Flow.Certificate.row c) pass.2.1 pass.2.2.1 _ v listed
    (by have count := countAbove_le d v; unfold stdFuel; omega)

theorem checked_root_derives (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (accepted : check productionList d c = true) (v : Vertex) (listed : v ∈ d.NODES)
    (terminal : (Graph.neighborhood.outgoing v d).isEmpty = true) : DLDS.NaturalDeduction.Derives [] v.FORMULA := by
  have roots := ((check_iff productionList d c).mp accepted).2.2.2 v listed terminal
  obtain ⟨r,member⟩ := List.exists_mem_of_ne_nil _ roots.1
  have route := stored_subset_evaluate productionList d c accepted v listed member
  obtain ⟨t,formed,formula,deps⟩ := DLDS.Compression.Output.route_sound productionList d _ v r route
  exact extracted_certificate_sound formed formula
    ((normalizeDep_eq_nil_iff _).mp (deps.trans (roots.2 r member).1))

/-- If the justified-subset verifier accepts encoded bits for a goal, that formula is derivable from empty assumptions. -/
theorem _root_.DLDS.Size.JustifiedSubset.sound (goal : Formula) (bits : DLDS.Bits)
    (accepted : verifyGoal goal bits = true) : DLDS.NaturalDeduction.Derives [] goal := by
  unfold verifyGoal at accepted
  cases decoded : DLDS.Encoding.decode bits with
  | none => simp [decoded] at accepted
  | some p =>
    simp only [decoded,checkGoal,Bool.and_eq_true] at accepted
    obtain ⟨v,listed,terminal,formula⟩ :=
      (DLDS.Flow.Goal.hasRoot_iff goal p.graph).mp accepted.2
    simpa only [formula] using checked_root_derives p.productionList p.graph p.certificate
      accepted.1 v listed terminal

theorem of_combinedRoutes_check (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (accepted : DLDS.Compression.Output.check productionList d c = true) : check productionList d c = true := by
  have pass := (DLDS.Flow.Certificate.check_iff _ _ _).mp accepted
  apply (check_iff productionList d c).mpr
  refine ⟨pass.1,pass.2.1.1.1,?_,pass.2.2⟩
  intro v listed
  have eq := pass.2.1.2 v listed
  simp only [_root_.DLDS.Flow.Certificate.expectedRow,pass.1.1] at eq
  exact eq ▸ List.Subset.refl _

theorem of_combinedRoutes_verifyGoal (goal : Formula) (bits : DLDS.Bits)
    (accepted : DLDS.Flow.verifyGoal goal bits = true) : verifyGoal goal bits = true := by
  obtain ⟨p,decoded,pass⟩ := (DLDS.Flow.verifyGoal_iff goal bits).mp accepted
  unfold verifyGoal
  rw [decoded]
  have parts : DLDS.Flow.check p = true ∧ DLDS.hasGoal goal p.graph = true :=
    (by simpa only [DLDS.Flow.checkGoal, Bool.and_eq_true] using pass)
  simp only [checkGoal,Bool.and_eq_true]
  exact ⟨of_combinedRoutes_check p.productionList p.graph p.certificate parts.1,parts.2⟩

theorem verifyGoal_encode (goal : Formula) (p : DLDS.ReceiverPackage) :
    verifyGoal goal (DLDS.Encoding.encode p) = checkGoal goal p := by
  simp only [verifyGoal,DLDS.Encoding.decode,DLDS.Encoding.encode,DLDS.Encoding.BitCost.package_roundtrip]

def filteredKernel (keep : Vertex → _root_.DLDS.Flow.Routes.Route → Bool) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) :
    _root_.DLDS.Flow.Kernel where
  step d prior v := (DLDS.Compression.Output.step productionList d prior v).filter (keep v)
  congr d v a b agree := by
    change (DLDS.Flow.ProductionRows.step productionList d a v).filter (keep v) =
      (DLDS.Flow.ProductionRows.step productionList d b v).filter (keep v)
    rw [DLDS.Flow.ProductionRows.step_congr productionList d v a b agree]

def filtered (keep : Vertex → _root_.DLDS.Flow.Routes.Route → Bool) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) : _root_.DLDS.Flow.Certificate :=
  ⟨d,_root_.DLDS.Flow.Kernel.computedRows (filteredKernel keep productionList) d (stdFuel d)⟩


theorem lookup_map_rows (vs : List Vertex) (f : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex) :
    DLDS.Flow.Kernel.lookup (vs.map fun u => (u,f u)) v = if v ∈ vs then f v else [] := by
  induction vs with
  | nil => simp [DLDS.Flow.Kernel.lookup,_root_.DLDS.Flow.Routes.Rows.lookup?]
  | cons u vs ih =>
    by_cases same : u = v
    · subst u
      simp [DLDS.Flow.Kernel.lookup,_root_.DLDS.Flow.Routes.Rows.lookup?]
    · simp only [List.map_cons,DLDS.Flow.Kernel.lookup,_root_.DLDS.Flow.Routes.Rows.lookup?,List.find?_cons]
      simp only [show (u == v) = false from beq_eq_false_iff_ne.mpr same]
      change DLDS.Flow.Kernel.lookup (vs.map fun u => (u,f u)) v = _
      rw [ih]
      simp [Ne.symm same]


def zeroAction (t : DLDS.NaturalDeduction.Tree) : DLDS.ReceiverPackage :=
  DLDS.Compression.Output.packageOf (_root_.DLDS.Compression.Output.exportState
    ⟨DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t,DLDS.Flow.ProductionRows.treeProductions t⟩)

def originalContexts (t : DLDS.NaturalDeduction.Tree) (v : Vertex) : List Dep :=
  (((zeroAction t).certificate.rows.filter fun row =>
    row.1.LEVEL == v.LEVEL && row.1.FORMULA == v.FORMULA).flatMap
    fun row => row.2.map fun r => _root_.DLDS.Flow.normalizeDep r.1).eraseDups

def originalKeepFrom (base : DLDS.ReceiverPackage) (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) : Bool :=
  let deps := ((base.certificate.rows.filter fun row =>
    row.1.LEVEL == v.LEVEL && row.1.FORMULA == v.FORMULA).flatMap
    fun row => row.2.map fun r => _root_.DLDS.Flow.normalizeDep r.1).eraseDups
  deps.contains (_root_.DLDS.Flow.normalizeDep r.1)

def originalKeep (t : DLDS.NaturalDeduction.Tree) : Vertex → _root_.DLDS.Flow.Routes.Route → Bool := originalKeepFrom (zeroAction t)

theorem originalKeep_iff (t : DLDS.NaturalDeduction.Tree) (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) :
    originalKeep t v r = true ↔ _root_.DLDS.Flow.normalizeDep r.1 ∈ originalContexts t v := by
  simp only [originalKeep,originalKeepFrom,originalContexts,List.contains_iff_mem]

def package (t : DLDS.NaturalDeduction.Tree) (s : DLDS.Compression.Fusion.State) : DLDS.ReceiverPackage :=
  let exported := _root_.DLDS.Compression.Output.exportState s
  let base := zeroAction t
  ⟨exported.graph,exported.productionList,filtered (originalKeepFrom base) exported.productionList exported.graph⟩


end DLDS.Size.Witness
