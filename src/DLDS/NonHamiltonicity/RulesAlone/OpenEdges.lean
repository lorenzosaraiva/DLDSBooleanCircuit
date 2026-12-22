import DLDS.NonHamiltonicity.RulesAlone.ProtectedInputs

/-!
Each premise of the generated body starts with a nonempty label. Tracking these premises
through contraction gives the outgoing edge and the incoming edges at a fresh vertex.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open NonHamiltonicity NonHamiltonicity.GraphProof NonHamiltonicity.Constructions.HamiltonianEncoding

def OpenPorts (t : ProofTree) : Prop :=
  t.dependencies ≠ [] ∧ ∀ l num, ∀ e ∈ (encodeNDTreeAt t l num).edges, e.DEPENDENCY ≠ []

variable {t b : ProofTree} {a f : Formula} {i j n k v w : Nat}

theorem open_hyp (a : Formula) : OpenPorts (.hyp a) :=
  ⟨by simp [NaturalDeduction.Tree.dependencies],fun _ _ _ h => (List.not_mem_nil h).elim⟩

theorem nonempty_label {xs : List Formula} (h : xs ≠ []) : Flow.normalizeDep xs ≠ [] := by
  obtain ⟨x,hx⟩ := List.exists_mem_of_ne_nil _ h
  exact List.ne_nil_of_mem (Flow.Routes.mem_normalizeDep.mpr hx)

theorem open_elim (left : OpenPorts t) (right : OpenPorts b) :
    OpenPorts (.elim a f t b) := by
  constructor
  · obtain ⟨x,hx⟩ := List.exists_mem_of_ne_nil _ left.1
    exact List.ne_nil_of_mem (List.mem_eraseDups.mpr (List.mem_append_left _ hx))
  · intro l num e he
    simp only [encodeNDTreeAt,List.mem_cons,List.mem_append] at he
    rcases he with rfl|rfl|mem|mem
    · exact nonempty_label left.1
    · exact nonempty_label right.1
    · exact left.2 _ _ _ mem
    · exact right.2 _ _ _ mem

theorem open_intro (child : OpenPorts t) (keep : f ∈ t.dependencies) (ne : f ≠ a) :
    OpenPorts (.intro a result t) := by
  constructor
  · exact List.ne_nil_of_mem (List.mem_eraseDups.mpr (List.mem_filter.mpr ⟨keep,bne_iff_ne.mpr ne⟩))
  · intro l num e he
    rcases List.mem_cons.mp he with rfl|mem
    · exact nonempty_label child.1
    · exact child.2 _ _ _ mem

theorem open_cases (i : Nat) (vs : List Nat) (br : Nat → ProofTree) (each : ∀ v, OpenPorts (br v))
    (p : ProofTree) (prior : OpenPorts p) : OpenPorts (applyCases i vs p br) := by
  induction vs generalizing p with
  | nil => exact open_elim prior (open_hyp _)
  | cons x xs ih => exact ih _ (open_elim prior (each x))

theorem open_obstruction : OpenPorts (obstruction i v j w) :=
  open_elim (open_hyp _) (open_hyp _)

theorem open_branch (e : Nat → Nat → Bool) (n fuel : Nat) (xs : List Nat) (u : Nat) :
    OpenPorts (branch e n fuel xs u) := by
  induction fuel generalizing xs u with
  | zero =>
    rw [branch,PathGraph.closing]
    refine open_intro (f:=position n u >> (position (n+1) (xs.headD u) >> result))
      (open_elim open_obstruction (open_elim (open_hyp _) (open_hyp _))) ?_ ?_
    · simp [NaturalDeduction.Tree.dependencies,obstruction]
    · intro eq;cases eq
  | succ k ih =>
    rw [branch]
    apply open_intro _ (case_dep ..) (totality_ne_position _ _ _)
    apply open_cases _ _ _ _ _ (open_hyp _)
    intro v
    split
    · exact open_obstruction
    · split
      · exact ih _ _
      · exact open_obstruction

theorem open_body (e : Nat → Nat → Bool) (n : Nat) : OpenPorts (body e n) :=
  open_cases _ _ _ (open_branch e n _ []) _ (open_hyp _)

def Labelled (g : Graph) (k : Nat) : Prop :=
  ∀ e ∈ g.EDGES, k < e.START.LEVEL → e.START.COLLAPSED = false → e.DEPENDENCY ≠ []

theorem open_labels (ports : OpenPorts b) (ctx : List Formula) (l num : Nat) :
    ∀ e ∈ (encodeNDTreeAt (closeOver ctx b) l num).edges,
      l + ctx.length < e.START.LEVEL → e.DEPENDENCY ≠ [] := by
  induction ctx generalizing l num with
  | nil => exact fun e he _ => ports.2 _ _ e he
  | cons a xs ih =>
    intro e he ht
    rcases List.mem_cons.mp he with rfl|mem
    · change l + (a::xs).length < (encodeNDTreeAt _ (l+1) (num+1)).root.LEVEL at ht
      rw [encodeNDTreeAt_root_level,List.length_cons] at ht;omega
    · exact ih (l+1) (num+1) _ mem (by rw [List.length_cons] at ht;omega)

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction Flow Flow.Semantic

def Bare (g : Graph) (k : Nat) : Prop :=
  ∀ e ∈ g.EDGES, e.START.COLLAPSED = false → e.COLOUR = 0 ∧
   (k < e.START.LEVEL → e.DEPENDENCY ≠ []) ∧
   ∀ i ∈ g.EDGES, i.START = e.START → i = e

structure BasePorts (g : Graph) (k : Nat) : Prop where
  bare : Bare g k
  template : FreshTemplates g
  heads : NonemptyPaths g
  numbers : (g.NODES.map Vertex.NUMBER).Nodup
  edges : g.EDGES.Nodup

structure PortsOK (g : Graph) (k : Nat) : Prop extends BasePorts g k where
  order : RightFresh g.NODES

variable {t : ProofTree} {g h : Graph} {n k : Nat} {s : State} {u v x : Vertex}
  {p : Contraction.Plan} {rest : List (Vertex × Vertex)}

theorem initial_ports (src : GeneratedFamily t) (labels : Labelled (ndTreeToGraph t) k) :
    PortsOK (Compression.initial t).graph k := by
  refine ⟨⟨?_,?_,fun _ mem => (List.not_mem_nil mem).elim,encodeNDTreeAt_node_numbers_nodup t 0 1,
    List.Nodup.of_map Deduction.START (encodeNDTreeAt_edge_starts_nodup t 0 1)⟩,?_⟩
  · intro e he fresh
    exact ⟨ndTreeToGraph_edges_colour_zero t e he,fun h => labels e he h fresh,
      fun i hi eq => First.tree_outgoing_unique t _ _ hi he eq⟩
  · intro x hx _
    exact ⟨AuthorizedOriginalSeparation.tree_rule _ (generated_tree_properties src).1 x hx,
      ndTreeToGraph_hypothesesHaveNoIncoming t x hx⟩
  · intro u v mem
    exact ndTreeToGraph_nodes_uncollapsed _ _ (Adaptive.pair_sound _ _ _ mem).2.1

theorem Bare.move (old : Bare g k) {c : Deduction → Deduction}
    (m : CollapseMap g h u v (Contraction.replacement u v) (location u v) c) :
    Bare h k := by
  intro e he fresh
  obtain ⟨j,hj,rfl⟩ := m.edges _ he
  rw [m.start] at fresh
  have same := loc_fixed fresh
  have diff : location u v j.START ≠ Contraction.replacement u v := by
    intro eq;rw [eq] at fresh;contradiction
  have fields := m.ordinary j diff
  have bare := old _ hj (by rwa [same] at fresh)
  rw [m.start,same,fields.1,fields.2]
  refine ⟨bare.1,bare.2.1,?_⟩
  intro i hi eq
  obtain ⟨l,hl,rfl⟩ := m.edges _ hi
  rw [m.start] at eq
  exact congrArg c (bare.2.2 _ hl (loc_inj fresh (eq.trans same.symm)))

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction Flow Flow.Semantic Flow.Routes

variable {t : ProofTree} {g : Graph} {k : Nat} {s : State} {x y : Vertex} {e i : Deduction}

theorem out_ne (src : GeneratedFamily t) (past : Reach t s) (hx : x ∈ s.graph.NODES)
    (pos : 0 < x.LEVEL) : outgoing s.graph x ≠ [] := by
  obtain ⟨wf,cl,ctx,b,eq,_⟩ := generated_tree_properties src
  obtain ⟨i,hi,here⟩ := (frame_of_reach eq wf cl past).shape.2.2 _ hx pos
  exact List.ne_nil_of_mem ((Fan.outgoing_member _ _ _).mpr ⟨hi,here⟩)

theorem single_out (nd : g.EDGES.Nodup) (ne : outgoing g x ≠ [])
    (same : ∀ e ∈ g.EDGES, e.START = x → ∀ i ∈ g.EDGES, i.START = x → e = i) :
    ∃ r, outgoing g x = [r] := by
  have nodup : (outgoing g x).Nodup := nd.filter _
  cases out : outgoing g x with
  | nil => contradiction
  | cons r rs =>
    cases rs with
    | nil => exact ⟨_,rfl⟩
    | cons j js =>
      obtain ⟨hr,sr⟩ := (Fan.outgoing_member _ x r).mp (by rw [out];simp)
      obtain ⟨hj,sj⟩ := (Fan.outgoing_member _ x j).mp (by rw [out];simp)
      simp [out,same r hr sr j hj sj] at nodup

theorem BasePorts.inputs (ports : BasePorts g k) (hx : x ∈ g.NODES)
    (fresh : x.COLLAPSED = false) (der : x.HYPOTHESIS = false)
    (he : e ∈ g.EDGES) (hi : i ∈ g.EDGES) (a : e.END = x)
    (b : i.END = x) (same : e.START.FORMULA = i.START.FORMULA) : e = i :=
  AuthorizedOriginalSeparation.equal_formula_incoming g x (ports.template x hx fresh).1 der e i
    (mem_incoming_of_mem_edges_end_eq _ _ he a) (mem_incoming_of_mem_edges_end_eq _ _ hi b) same

def Ends (g : Graph) (x : Vertex) : Prop :=
  ((outgoing g x).all fun e => g.NODES.contains e.END && e.END.LEVEL+1 == x.LEVEL) = true

theorem ends_of_domain (wf : WellFormed g) (x : Vertex) : Ends g x := by
  apply List.all_eq_true.mpr
  intro e he
  obtain ⟨mem,here⟩ := (Fan.outgoing_member _ _ _).mp he
  exact Bool.and_eq_true_iff.mpr ⟨List.contains_iff_mem.mpr (domain_endpoints _ wf _ mem).2,
    beq_iff_eq.mpr ((domain_levels _ wf _ mem).symm.trans (congrArg Vertex.LEVEL here))⟩

def Heads (g : Graph) (x : Vertex) : Prop :=
  ((arriving g x).all fun r => r.COLOURS.head? == some 0) = true

structure Outlet (g : Graph) (x : Vertex) (r : Deduction) : Prop where
  kind : ∃ j, Contraction.freshKind g x = some j ∧ (j == Contraction.Kind.hypothesis) = false
  out : outgoing g x = [r]
  attached : Contraction.attachedFresh g x r = true
  heads : Heads g x

theorem BasePorts.heads_at (ports : BasePorts s.graph k) (src : GeneratedFamily t) (past : Reach t s)
    (fresh : x.COLLAPSED = false) : Heads s.graph x := by
  obtain ⟨wf,cl,ctx,b,eq,_⟩ := generated_tree_properties src
  have paths := (frame_of_reach eq wf cl past).walks
  apply List.all_eq_true.mpr
  intro a ha
  obtain ⟨mem,atX⟩ := List.mem_filter.mp ha
  have dest : a.END = x := beq_iff_eq.mp atX
  apply beq_iff_eq.mpr
  cases word : a.COLOURS with
  | nil => exact (ports.heads _ mem word).elim
  | cons c cs =>
    obtain ⟨e,he,start,colour,_⟩ := WalkImages.walk_cons_view (paths _ mem) word
    exact congrArg some (colour.symm.trans (ports.bare _ he (by rwa [start,dest])).1)

theorem BasePorts.outlet (ports : BasePorts s.graph k) (src : GeneratedFamily t) (past : Reach t s)
    (hx : x ∈ s.graph.NODES) (der : x.HYPOTHESIS = false) (fresh : x.COLLAPSED = false)
    (ht : k < x.LEVEL) (high : FreshAbove s.graph x.LEVEL) : ∃ r, Outlet s.graph x r := by
  have wf := formed_replay src past
  have shape := ports.template _ hx fresh
  obtain ⟨r,out⟩ := single_out ports.edges (out_ne src past hx (by omega))
    (fun e he es i hi is' => (ports.bare i hi (by rwa [is'])).2.2 _ he (es.trans is'.symm))
  have ordinary (e : Deduction) (he : e ∈ s.graph.EDGES) (hf : e.START.COLLAPSED = false)
      (h : k < e.START.LEVEL) : Contraction.ordinary e = true := by
    have b := ports.bare _ he hf
    simp [Contraction.ordinary,b.1,b.2.1 h]
  have clean : (incoming s.graph x).all Contraction.ordinary = true := by
    apply List.all_eq_true.mpr
    intro e he
    obtain ⟨mem,eq⟩ := List.mem_filter.mp he
    have dest : e.END = x := beq_iff_eq.mp eq
    have level := domain_levels _ wf _ mem
    rw [dest] at level
    exact ordinary _ mem (high.1 _ (domain_endpoints _ wf _ mem).1 (by omega)) (by omega)
  obtain ⟨j,hj⟩ := fresh_kind_of_template _ _ fresh shape.1 shape.2 clean
  have other : (j == Contraction.Kind.hypothesis) = false := by
    rcases derived_kind hj der with h|h <;> simp [h]
  refine ⟨r,⟨j,hj,other⟩,out,?_,ports.heads_at src past fresh⟩
  obtain ⟨mem,start⟩ := (Fan.outgoing_member _ x r).mp (by rw [out];simp)
  have valid := ordinary _ mem (by rwa [start]) (by rwa [start])
  have endOK := List.all_eq_true.mp (ends_of_domain wf x) r (by rw [out];simp)
  have nd : ((incoming s.graph x).map Deduction.START).Nodup := by
    apply (show (incoming s.graph x).Nodup from ports.edges.filter _).map_on
    intro e he i hi eq
    exact ports.inputs hx fresh der (List.mem_filter.mp he).1 (List.mem_filter.mp hi).1
      (beq_iff_eq.mp (List.mem_filter.mp he).2) (beq_iff_eq.mp (List.mem_filter.mp hi).2)
      (congrArg Vertex.FORMULA eq)
  have len := ((List.perm_ext_iff_of_nodup (List.eraseDups_nodup' _) nd).mpr
    (fun _ => List.mem_eraseDups)).length_eq
  simp only [List.length_map] at len
  unfold Contraction.attachedFresh
  simp only [Bool.and_eq_true,valid,len,beq_self_eq_true,and_true,true_and]
  refine ⟨⟨(Bool.and_eq_true_iff.mp endOK).1,(Bool.and_eq_true_iff.mp endOK).2⟩,?_⟩
  apply List.all_eq_true.mpr
  intro i hi
  obtain ⟨m,atX⟩ := List.mem_filter.mp hi
  have target : i.END = x := beq_iff_eq.mp atX
  have lev := domain_levels _ wf _ m
  rw [target] at lev
  exact Bool.and_eq_true_iff.mpr ⟨Bool.and_eq_true_iff.mpr
    ⟨List.contains_iff_mem.mpr (domain_endpoints _ wf _ m).1,beq_iff_eq.mpr lev⟩,
    bne_iff_ne.mpr (fun eq => by rw [eq] at lev;omega)⟩

end DLDS.NonHamiltonicity.RulesAlone
