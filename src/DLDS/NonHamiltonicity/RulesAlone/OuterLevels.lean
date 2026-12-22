import DLDS.NonHamiltonicity.PositionalProof.MissingClosure
import DLDS.NonHamiltonicity.RulesAlone.ProductionCoverage

/-!
The outer introductions of a closed tree have unique vertices at their levels. Contractions
below these introductions preserve their edges and the paths needed to discharge assumptions.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.HorizontalCompressionInput Compression.Fusion
open Compression.SharingFamily Compression.SharingFamily.Prefix
open Compression.Ancestry Compression.Ancestry.Uniform
open Flow Flow.Routes Flow.AuthorizedColourWalk

variable {s z : State} {u v : Vertex} {ph : Phase} {p : Contraction.Plan}
  {a : Adaptive.Action s} {root : Vertex} {d g h : Graph} {k : Nat}

structure OuterSegment (k : Nat) (d g : Graph) : Prop where
  node : ∀ x ∈ g.NODES, x.LEVEL ≤ k → x ∈ d.NODES
  edge : ∀ e ∈ g.EDGES, e.START.LEVEL ≤ k → e ∈ d.EDGES

theorem OuterSegment.chain (l : OuterSegment k d g) (m : OuterSegment k g h) : OuterSegment k d h :=
  ⟨fun x hx b => l.node x (m.node x hx b) b,fun e he b => l.edge e (m.edge e he b) b⟩

theorem low_of_map {fresh : Vertex} {f : Vertex → Vertex} {c : Deduction → Deduction}
    (m : CollapseMap d h u v fresh f c) (hi : k < fresh.LEVEL)
    (levels : UnitLevels h) : OuterSegment k d h := by
  have fixed (x : Vertex) (b : (f x).LEVEL ≤ k) : f x = x := by
    apply m.fixed
    intro eq
    rw [eq] at b
    omega
  constructor
  · intro x hx b
    obtain ⟨y,hy,rfl⟩ := m.nodes x hx
    rwa [fixed y b]
  · intro e he b
    obtain ⟨i,hi',rfl⟩ := m.edges e he
    have endLt : (f i.END).LEVEL ≤ k := by
      have link := levels _ he
      rw [m.finish] at link
      omega
    rw [m.start] at b
    obtain ⟨col,dep⟩ := m.ordinary i (by intro eq; rw [eq] at b; omega)
    have es := (m.start i).trans (fixed _ b)
    have et := (m.finish i).trans (fixed _ endLt)
    have eq : c i = i := by
      generalize c i = j at es et col dep ⊢
      cases j; cases i; simp_all only
    rwa [eq]

theorem low_plan (pair : EdgeMapProof.Pair d u v) (hi : k < u.LEVEL)
    (levels : UnitLevels (Contraction.rewrite d u v p)) : OuterSegment k d (Contraction.rewrite d u v p) := by
  have lev := pair.lev
  have fresh : k < (Contraction.replacement u v).LEVEL := hi
  have fixed (x : Vertex) (b : (location u v x).LEVEL ≤ k) : location u v x = x := by
    rw [location_point] at b ⊢
    split at b
    · omega
    · rename_i neg; exact if_neg neg
  constructor
  · intro x hx b
    obtain ⟨y,hy,rfl⟩ := filtered_preimage d.NODES u v _ _ (location_point u v) x hx
    rwa [fixed y b]
  · intro e he b
    have ht : e.END.LEVEL ≤ k := by have eq := levels e he; omega
    simp only [Contraction.rewrite,List.mem_eraseDups,List.mem_map,List.mem_append] at he
    obtain ⟨i,mem,rfl⟩ := he
    change (location u v i.START).LEVEL ≤ k at b
    change (location u v i.END).LEVEL ≤ k at ht
    change edge (location u v i.START) (location u v i.END) i.COLOUR i.DEPENDENCY ∈ d.EDGES
    rw [fixed _ b,fixed _ ht]
    rcases mem with kept|added
    · exact (List.mem_filter.mp kept).1
    · have src : i.START = Contraction.replacement u v := by
        split at added
        · obtain rfl := List.mem_singleton.mp added; rfl
        · rcases List.mem_append.mp added with left|right
          · obtain ⟨_,_,rfl⟩ := List.mem_map.mp left; rfl
          · obtain rfl := List.mem_singleton.mp right; rfl
      rw [src,EdgeMapProof.atNew] at b
      omega

theorem movement (pair : EdgeMapProof.Pair d u v) (b : EdgeMapProof.Boundary d u v p) :
    EdgeMap d (deductionGraph d u v p) (location u v) (transportDeduction u v p) := by
  refine ⟨?_,fun _ => rfl,fun _ => rfl⟩
  intro e he
  change _ ∈ (Contraction.rewrite d u v p).EDGES
  cases mode : p.edgeCase
  · exact Flow.Fusion.mapped_edge_member _ _ _ _ mode pair.ne b.left b.right e he
  · by_cases hl : e.START = u
    · have mem : e ∈ p.leftOutgoing := by
        rw [b.left]; exact (Fan.outgoing_member _ _ _).mpr ⟨he,hl⟩
      simpa [transportDeduction,transportUse,hl,mode,b.common mode e mem,EdgeMapProof.atLeft]
        using EdgeMapProof.commonUse b mode
    by_cases hr : e.START = v
    · have mem := (Fan.outgoing_member d v e).mpr ⟨he,hr⟩
      rw [b.right,List.mem_singleton] at mem
      have dest : e.END = p.rightOutgoing.END := by rw [mem]
      simpa [transportDeduction,transportUse,mode,dest,hl,hr,EdgeMapProof.atRight]
        using EdgeMapProof.commonUse b mode
    · have keep : MixedEliminationContraction.rewriteDeduction u v
          (Contraction.replacement u v) e ∈ (Contraction.rewrite d u v p).EDGES :=
        List.mem_eraseDups.mpr (List.mem_map.mpr
          ⟨e,List.mem_append_left _ (List.mem_filter.mpr ⟨he,by simp [hl,hr]⟩),rfl⟩)
      simpa [transportDeduction,transportUse,hl,hr,MixedEliminationContraction.rewriteDeduction,location]
        using keep

theorem plan_paths (s : State) (pair : EdgeMapProof.Pair s.graph u v) (b : EdgeMapProof.Boundary s.graph u v p)
    (prior : Realized s.graph) : Realized (deduction s u v p).graph := by
  have mapping := movement pair b
  intro r hr
  simp only [deduction,deductionGraph,List.mem_eraseDups,records,List.mem_append] at hr
  rcases hr with (kept|left)|right
  · obtain ⟨i,hi,member⟩ := List.mem_flatMap.mp kept
    exact carry_sound mapping (prior i (List.mem_filter.mp hi).1) r member
  · exact side_sound mapping prior u p.leftKind r left
  · exact side_sound mapping prior v p.rightKind r right

theorem schedule_low (pair : EdgeMapProof.Pair s.graph u v) (hi : k < u.LEVEL)
    (h : AncestrySchedule.action ph s u v = some a) (levels : UnitLevels a.next.graph) :
    OuterSegment k s.graph a.next.graph := by
  unfold AncestrySchedule.action at h
  cases q : AncestrySchedule.next ph s u v with
  | none => simp [q] at h
  | some out =>
    obtain ⟨name,z⟩ := out
    simp only [q,Bind.bind,Option.bind] at h
    split at h
    · cases h
      change OuterSegment k s.graph z.graph
      change UnitLevels z.graph at levels
      cases ph with
      | mde =>
        obtain ⟨l,r,model⟩ := Ancestry.Existence.next_model s u v name z q
        rw [model.1] at levels ⊢
        exact low_of_map (mde_collapse s u v l r pair.form) hi levels
      | mue =>
        simp only [AncestrySchedule.next] at q
        split at q
        · rename_i p hp
          split at q
          · cases q; exact low_of_map (deduction_collapse s u v p hp) hi levels
          · contradiction
        · cases j : joint s u v with
          | none => simp [j] at q
          | some y =>
            simp only [j,Option.map_some,Option.some.injEq,Prod.mk.injEq] at q
            obtain ⟨_,rfl⟩ := q
            obtain ⟨_,m⟩ := joint_collapse s u v _ pair.ne pair.form j
            exact low_of_map m hi levels
    · contradiction

theorem origin (pair : EdgeMapProof.Pair s.graph u v) (h : rulesStep ph s u v = .ok a) :
    AncestrySchedule.action ph s u v = some a ∨
    ∃ p, EdgeMapProof.Boundary s.graph u v p ∧ a.next = deduction s u v p := by
  rcases rules_origin h with ok|sep
  · cases guard : GuardedContraction.action ph s u v with
    | some z =>
      simp only [EmptyRoute.action,guard] at ok
      cases ok
      cases ph with
      | mde => exact .inl guard
      | mue =>
        cases hp : Contraction.plan s.graph u v with
        | error msg =>
          simp only [GuardedContraction.action,hp] at guard; exact .inl guard
        | ok p =>
          simp only [GuardedContraction.action,hp] at guard
          split at guard
          · exact .inl guard
          · split at guard
            · cases guard; exact .inr ⟨_,EdgeMapProof.ordinary hp,rfl⟩
            · contradiction
    | none =>
      cases ph with
      | mde => simp [EmptyRoute.action,guard] at ok
      | mue =>
        cases hp : EmptyRoute.plan s.graph u v with
        | error msg => simp [EmptyRoute.action,guard,hp] at ok
        | ok p =>
          simp only [EmptyRoute.action,guard,hp] at ok
          split at ok
          · cases ok; exact .inr ⟨_,EdgeMapProof.marked hp,rfl⟩
          · contradiction
  · obtain ⟨p,plan,eq⟩ := ContractionScan.separate_writer sep
    exact .inr ⟨p,EdgeMapProof.separate pair.ne plan,eq⟩

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.HorizontalCompressionInput Compression.CompressionInvariant
open Flow Flow.Routes Flow.GridCertificateSoundness Flow.ProductionFlow Flow.ProductionRows
open Flow.FlowBranchingGridBridge NonHamiltonicity NonHamiltonicity.GraphProof
open NonHamiltonicity.Constructions.HamiltonianEncoding

abbrev ProofTree := NaturalDeduction.Tree

theorem unique_spine (ctx : List Formula) (b : ProofTree) (l n : Nat)
    (x y : Vertex) (hx : x ∈ (encodeNDTreeAt (closeOver ctx b) l n).nodes)
    (hy : y ∈ (encodeNDTreeAt (closeOver ctx b) l n).nodes)
    (lev : x.LEVEL = y.LEVEL) (bound : x.LEVEL ≤ l + ctx.length) : x = y := by
  induction ctx generalizing l n with
  | nil =>
    have h := encoded_nodes_level_lower _ _ _ _ hx
    simp only [List.length_nil] at bound
    exact (encoded_root_level_unique _ _ _ _ hx (by omega)).trans
      (encoded_root_level_unique _ _ _ _ hy (by omega)).symm
  | cons f xs ih =>
    by_cases atRoot : x.LEVEL = l
    · exact (encoded_root_level_unique _ _ _ _ hx atRoot).trans
        (encoded_root_level_unique _ _ _ _ hy (lev.symm.trans atRoot)).symm
    simp only [closeOver,encodeNDTreeAt,List.mem_cons] at hx hy
    simp only [List.length_cons] at bound
    apply ih (l+1) (n+1) (hx.resolve_left (fun e => atRoot (congrArg Vertex.LEVEL e)))
      (hy.resolve_left (fun e => atRoot (lev.trans (congrArg Vertex.LEVEL e))))
    omega

theorem case_dep (i : Nat) (vs : List Nat) (p : ProofTree) (br : Nat → ProofTree) :
    totality i ∈ (applyCases i vs p br).dependencies := by
  induction vs generalizing p with
  | nil => simp [applyCases,NaturalDeduction.Tree.dependencies]
  | cons x xs ih => exact ih _

theorem body_open (e : Nat → Nat → Bool) (n : Nat) : (body e n).dependencies ≠ [] :=
  List.ne_nil_of_mem (case_dep 1 (vertices n) (.hyp (choices 1 (vertices n))) (branch e n (n-1) []))

def OuterEdges (g : Graph) (t : ProofTree) (l n k : Nat) : Prop :=
  ∀ e ∈ g.EDGES, l ≤ e.END.LEVEL → e.END.LEVEL < l+k → e ∈ (encodeNDTreeAt t l n).edges

variable {g : Graph} {l n k : Nat} {a b : Formula} {t : ProofTree}

theorem OuterEdges.child (keep : OuterEdges g (.intro a b t) l n (k+1)) : OuterEdges g t (l+1) (n+1) k := by
  intro e he lo hi
  have src := keep _ he (by omega) (by omega)
  rw [encodeNDTreeAt,List.mem_cons] at src
  exact src.resolve_left (fun h => by rw [h] at lo; change l+1 ≤ l at lo; omega)

theorem OuterEdges.premise (keep : OuterEdges g (.intro a b t) l n (k+1))
    (u : Use Vertex)
    (he : u.edge id (encodeNDTreeAt (.intro a b t) l n).root ∈ g.EDGES) :
    u.port = (encodeNDTreeAt t (l+1) (n+1)).root ∧ u.label = normalizeDep t.dependencies := by
  have mem := keep _ he (Nat.le_refl _) (show l < l+(k+1) by omega)
  have inc : u.edge id (encodeNDTreeAt (.intro a b t) l n).root ∈
      Graph.neighborhood.incoming (encodeNDTreeAt (.intro a b t) l n).root
        (dlds (encodeNDTreeAt (.intro a b t) l n).nodes (encodeNDTreeAt (.intro a b t) l n).edges []) := by
    rw [incoming_eq_filter]
    exact List.mem_filter.mpr ⟨mem,decide_eq_true rfl⟩
  rw [encodeNDTreeAt_intro_root_incoming,List.mem_singleton] at inc
  exact ⟨congrArg Deduction.START inc,congrArg Deduction.DEPENDENCY inc⟩

theorem limited (ctx : List Formula) (b : ProofTree) (nonempty : b.dependencies ≠ [])
    (outer : ctx ≠ []) (g : Graph) (l n fuel : Nat)
    (keep : OuterEdges g (closeOver ctx b) l n ctx.length) (r : Route)
    (hr : r ∈ ProductionRows.evaluate (productions g) g fuel
      (encodeNDTreeAt (closeOver ctx b) l n).root) :
    r.1 ⊆ normalizeDep (closeOver ctx b).dependencies := by
  induction ctx generalizing l n fuel r with
  | nil => contradiction
  | cons a xs ih =>
    let inner := closeOver xs b
    let w := (encodeNDTreeAt (.intro a inner.conclusion inner) l n).root
    have fixed : OuterEdges g (.intro a inner.conclusion inner) l n (xs.length+1) := keep
    cases fuel with
    | zero => cases hr
    | succ m =>
      cases (ProductionRows.mem_step_iff (productions g) g
        (ProductionRows.evaluate (productions g) g m) w r).mp hr with
      | hyp sel _ => exact False.elim (Bool.false_ne_true (EdgeMapProof.typing sel))
      | elim sel _ _ _ _ _ =>
        have maj := (fixed.premise _ (EdgeMapProof.incomingOf sel List.mem_cons_self)).1
        have minr := (fixed.premise _ (EdgeMapProof.incomingOf sel (List.mem_cons_of_mem _ List.mem_cons_self))).1
        have ill := beq_iff_eq.mp (EdgeMapProof.typing sel)
        rw [maj,minr] at ill
        exact False.elim (formula_ne_implication_self _ _ ill)
      | intro sel input cr cont =>
        rename_i f u seeds q tail word
        obtain ⟨port,lab⟩ := fixed.premise _ (EdgeMapProof.incomingOf sel List.mem_cons_self)
        have eq : a = f := (Formula.implication.inj (beq_iff_eq.mp (EdgeMapProof.typing sel))).1
        have sub : q.1 ⊆ normalizeDep inner.dependencies := by
          rw [port] at input
          by_cases none : xs = []
          · have nz : u.label ≠ [] := by
              rw [lab]
              intro nil
              apply nonempty; apply (FlowBranchingGridBridge.normalizeDep_eq_nil_iff _).mp
              simpa only [inner,none,closeOver] using nil
            have good : (u.label.isEmpty || depSetEq q.1 u.label) = true := by
              unfold cross at cr
              split at cr
              · assumption
              · contradiction
            have yes := (Bool.or_eq_true_iff.mp good).resolve_left (fun h => nz (List.isEmpty_iff.mp h))
            rw [← lab]
            exact fun x hx => ((depSetEq_eq_true_iff ..).mp yes x).mp hx
          · exact ih none _ _ _ fixed.child _ input
        change depRemove q.1 f ⊆ normalizeDep (NaturalDeduction.Tree.intro a inner.conclusion inner).dependencies
        rw [normalize_dependencies_intro,eq]
        intro x hx
        obtain ⟨inQ,ne⟩ := Routes.mem_depRemove.mp hx
        exact Routes.mem_depRemove.mpr ⟨sub inQ,ne⟩

end DLDS.NonHamiltonicity.RulesAlone
