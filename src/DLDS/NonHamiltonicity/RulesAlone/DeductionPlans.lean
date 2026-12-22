import DLDS.NonHamiltonicity.RulesAlone.AddressTransport

/-!
The kinds of the selected premises determine how a deduction contraction changes its edges. An
unselected fresh input keeps its address when the plan changes the colors of other inputs.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.MixedEliminationContraction
open Flow Flow.Routes

variable {g : Graph} {u v x : Vertex} {p : Contraction.Plan} {t : ProofTree}

def DerivedKind (k : Contraction.Kind) : Prop := k ≠ .extended ∧ k ≠ .hypothesis

structure Kinds (u v : Vertex) (p : Contraction.Plan) : Prop where
  pos : 0 < u.LEVEL
  fresh : v.COLLAPSED = false
  left : if u.COLLAPSED then p.leftKind = .extended else DerivedKind p.leftKind
  right : DerivedKind p.rightKind

theorem ordinary_kinds (hu : u.HYPOTHESIS = false) (hv : v.HYPOTHESIS = false)
    (matched : Contraction.plan g u v = .ok p) : Kinds u v p := by
  have m := Flow.Fusion.matched_boundary _ _ _ _ matched
  have left := m.leftKind
  refine ⟨(Flow.Fusion.matched_pair _ _ _ _ matched).2.2.1,fresh_plan matched,?_,?_⟩
  · split
    · rename_i eq; simpa [eq] using left
    · rename_i ne
      simp only [ne] at left
      rcases derived_kind left hu with eq|eq <;> simp [DerivedKind,eq]
  · rcases derived_kind m.rightKind hv with eq|eq <;> simp [DerivedKind,eq]

theorem marked_kinds (hu : u.HYPOTHESIS = false) (hv : v.HYPOTHESIS = false)
    (matched : EmptyRoute.plan g u v = .ok p) : Kinds u v p := by
  cases hp : Contraction.plan (EmptyRoute.mark g) u v with
  | error msg => simp [EmptyRoute.plan,hp,Except.map] at matched
  | ok q =>
    simp only [EmptyRoute.plan,hp,Except.map,Except.ok.injEq] at matched
    subst p
    obtain ⟨a,b,c,d⟩ := ordinary_kinds hu hv hp
    exact ⟨a,b,c,d⟩

theorem distinct_kinds (matcher : Graph → Vertex → Vertex → Except String Contraction.Plan)
    (ok : ∀ {d q}, matcher d u v = .ok q → Kinds u v q)
    (h : DistinctUses.distinctPlanUsing matcher g u v = .ok p) : Kinds u v p := by
  unfold DistinctUses.distinctPlanUsing at h
  split at h <;> try contradiction
  simp only [Bind.bind,Except.bind] at h
  split at h <;> try contradiction
  rename_i q step
  split at h <;> try contradiction
  cases h
  obtain ⟨a,b,c,d⟩ := ok step
  exact ⟨a,b,c,d⟩

theorem separate_kinds (hu : u.HYPOTHESIS = false) (hv : v.HYPOTHESIS = false)
    (h : DistinctUses.distinctPlan g u v = .ok p) : Kinds u v p := by
  unfold DistinctUses.distinctPlan at h
  split at h
  · rename_i q step
    cases h
    exact distinct_kinds _ (fun h => ordinary_kinds hu hv h) step
  · exact distinct_kinds _ (fun h => marked_kinds hu hv h) h

theorem Kinds.left_info (k : Kinds u v p) (notExt : p.leftKind ≠ .extended) :
    u.COLLAPSED = false ∧ DerivedKind p.leftKind := by
  have left := k.left
  cases eq : u.COLLAPSED
  · exact ⟨rfl,by simpa [eq] using left⟩
  · exact (notExt (by simpa [eq] using left)).elim

theorem Kinds.flag (k : Kinds u v p) (hu : u.HYPOTHESIS = false) (hv : v.HYPOTHESIS = false)
    (m : Moving u v p x) :
    x.COLLAPSED = false ∧ x.HYPOTHESIS = false ∧ (location u v x).COLLAPSED = true := by
  rcases m with rfl|⟨rfl,ne⟩
  · exact ⟨k.fresh,hv,by rw [EdgeMapProof.atRight];rfl⟩
  · exact ⟨(k.left_info ne).1,hu,by rw [EdgeMapProof.atLeft];rfl⟩

theorem Address.outgoing (a : Address (HorizontalCompressionInput.ndTreeToGraph t) g)
    {i e : Deduction} (hi : i ∈ g.EDGES) (he : e ∈ g.EDGES)
    (start : i.START = e.START) (fresh : e.START.COLLAPSED = false) : i.END = e.END := by
  obtain ⟨b,hb,bx,by'⟩ := a.cover.back i hi
  obtain ⟨c,hc,cx,cy⟩ := a.cover.back e he
  have eq : b.START = c.START := by
    rw [← a.fixed b.START (HorizontalCompressionInput.encodeNDTreeAt_edges_attached t 0 1 _ hb).1
      (by rwa [← bx,start]),← a.fixed c.START
      (HorizontalCompressionInput.encodeNDTreeAt_edges_attached t 0 1 _ hc).1 (by rwa [← cx])]
    exact bx.symm.trans (start.trans cx)
  rw [by',cy,First.tree_outgoing_unique t b c hb hc eq]

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.MixedEliminationContraction
open Compression.HorizontalCompressionInput
open Flow Flow.Routes

variable {g : Graph} {x y u v : Vertex} {p : Contraction.Plan} {t : ProofTree}
  {e : Deduction} {r : Ancestral}

theorem loc_fixed (fresh : (location u v x).COLLAPSED = false) : location u v x = x := by
  rw [location_point] at fresh ⊢
  split at fresh
  · contradiction
  · exact if_neg (by assumption)

theorem loc_inj (fresh : (location u v x).COLLAPSED = false) (eq : location u v y = location u v x) :
    y = x := by
  rw [← loc_fixed (x:=y) (u:=u) (v:=v) (by rwa [eq]),eq,loc_fixed fresh]

theorem side_end {k : Contraction.Kind} (noHyp : k ≠ .hypothesis)
    {f : Vertex → Vertex} {c : Deduction → Deduction} (mem : r ∈ side g f c x k) :
    k ≠ .extended ∧ ∃ i ∈ g.EDGES, i.END = x ∧ r.END = f i.START := by
  have ne : k ≠ .extended := by intro eq; simp [side,eq] at mem
  refine ⟨ne,?_⟩
  simp only [side,beq_eq_false_iff_ne.mpr noHyp,beq_eq_false_iff_ne.mpr ne,Bool.false_eq_true,if_false] at mem
  split at mem
  · obtain ⟨i,h,rest⟩ := List.mem_flatMap.mp mem
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp rest
    exact ⟨_,(List.mem_filter.mp h).1,beq_iff_eq.mp (List.mem_filter.mp h).2,rfl⟩
  · obtain ⟨_,_,rest⟩ := List.mem_flatMap.mp mem
    obtain ⟨i,h,rest⟩ := List.mem_flatMap.mp rest
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp rest
    exact ⟨_,(List.mem_filter.mp h).1,beq_iff_eq.mp (List.mem_filter.mp h).2,rfl⟩

theorem plan_idle (a : Address (ndTreeToGraph t) g) (k : Kinds u v p)
    (he : e ∈ g.EDGES) (src : ¬ Moving u v p e.START) (dst : ¬ Moving u v p e.END)
    (zero : e.COLOUR = 0) (none : e.START.COLLAPSED = true ∨ Quiet g e.START) :
    (transportDeduction u v p e).COLOUR = 0 ∧
    ((location u v e.START).COLLAPSED = true ∨ Quiet (deductionGraph g u v p) (location u v e.START)) := by
  constructor
  · have right : e.START ≠ v := fun eq => src (.inl eq)
    by_cases left : e.START = u
    · have ext : p.leftKind = .extended := by
        by_contra neg; exact src (.inr ⟨left,neg⟩)
      simp [transportDeduction,transportUse,left,ext,zero]
    · simp [transportDeduction,transportUse,left,right,zero]
  cases fresh : (location u v e.START).COLLAPSED
  · right
    have old : e.START.COLLAPSED = false := by rwa [loc_fixed fresh] at fresh
    have q := none.resolve_left (by simp [old])
    intro r hr eq
    have bad (i : Deduction) (hi : i ∈ g.EDGES) (moved : Moving u v p i.END)
        (hit : r.END = location u v i.START) : False := by
      have ends := a.outgoing hi he (loc_inj fresh (hit.symm.trans eq)) old
      rw [ends] at moved
      exact dst moved
    simp only [deductionGraph,List.mem_eraseDups,records,List.mem_append] at hr
    rcases hr with (keep|left)|right
    · obtain ⟨b,hb,h⟩ := List.mem_flatMap.mp keep
      obtain ⟨_,_,rfl⟩ := List.mem_map.mp h
      exact q _ (List.mem_filter.mp hb).1 (loc_inj fresh eq)
    · have noHyp : p.leftKind ≠ .hypothesis := by
        by_cases ext : p.leftKind = .extended
        · simp [ext]
        · exact (k.left_info ext).2.2
      obtain ⟨ne,i,hi,m,hit⟩ := side_end noHyp left
      exact bad _ hi (.inr ⟨m,ne⟩) hit
    · obtain ⟨_,i,hi,m,hit⟩ := side_end k.right.2 right
      exact bad _ hi (.inl m) hit
  · exact .inl rfl

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.MixedEliminationContraction
open Compression.HorizontalCompressionInput
open Flow Flow.Routes

variable {g : Graph} {x u v : Vertex} {p : Contraction.Plan} {t : ProofTree} {s : State}

def SelectedFresh (u v x : Vertex) : Prop :=
  x = v ∨ x = u ∧ u.COLLAPSED = false

def CleanInputs (g : Graph) (u v : Vertex) : Prop :=
  ∀ i ∈ g.EDGES, SelectedFresh u v i.END →
    i.START.COLLAPSED = false ∧ ZeroAt g id i.START

theorem Kinds.moves (k : Kinds u v p) (h : Moving u v p x) : SelectedFresh u v x := by
  rcases h with eq|⟨eq,ne⟩
  · exact .inl eq
  · exact .inr ⟨eq,(k.left_info ne).1⟩

theorem SelectedFresh.level (h : SelectedFresh u v x) (eq : u.LEVEL = v.LEVEL) : x.LEVEL = u.LEVEL := by
  rcases h with rfl|⟨rfl,_⟩
  · exact eq.symm
  · rfl

theorem plan_colour {e : Deduction} (k : Kinds u v p) (z : e.COLOUR = 0)
    (ne : (transportDeduction u v p e).COLOUR ≠ 0) :
    p.edgeCase = false ∧ SelectedFresh u v e.START := by
  cases mode : p.edgeCase
  · refine ⟨rfl,?_⟩
    by_cases left : e.START = u
    · have ext : p.leftKind ≠ .extended := by
        intro eq; simp [transportDeduction,transportUse,left,eq,z] at ne
      exact k.moves (.inr ⟨left,ext⟩)
    · by_cases right : e.START = v
      · exact .inl right
      · simp [transportDeduction,transportUse,left,right,z] at ne
  · simp [transportDeduction,transportUse,mode,z] at ne

theorem plan_send (pair : EdgeMapProof.Pair g u v) (bd : EdgeMapProof.Boundary g u v p) (k : Kinds u v p)
    (i : Deduction) (hi : i ∈ g.EDGES) (e : Deduction) (he : e ∈ g.EDGES)
    (eq : i.END = e.START) (moved : Moving u v p e.START)
    (es : List Deduction) (prev : Quiet g e.START ∧ es = [] ∨ Recorded g e.START (e :: es)) :
    Recorded (deductionGraph g u v p) (location u v i.START)
      (transportDeduction u v p i :: transportDeduction u v p e :: es.map (transportDeduction u v p)) := by
  rcases moved with right|⟨left,ne⟩
  · rw [right] at prev
    exact push_side k.right (movement pair bd) (fun _ h =>
      List.mem_eraseDups.mpr (List.mem_append_right _ h)) hi he (eq.trans right) right prev
  · rw [left] at prev
    exact push_side (k.left_info ne).2 (movement pair bd) (fun _ h =>
      List.mem_eraseDups.mpr (List.mem_append_left _ (List.mem_append_right _ h))) hi he
      (eq.trans left) left prev

def deduction_shift (a : Address (ndTreeToGraph t) s.graph)
    (pair : EdgeMapProof.Pair s.graph u v) (bd : EdgeMapProof.Boundary s.graph u v p) (k : Kinds u v p)
    (hu : u.HYPOTHESIS = false) (hv : v.HYPOTHESIS = false) (lev : UnitLevels s.graph)
    (clean : CleanInputs s.graph u v) :
    Shift s.graph (deduction s u v p).graph where
  f := location u v
  c := transportDeduction u v p
  moves := Moving u v p
  cover := EdgeMapProof.deduction_cover pair bd
  edges := movement pair bd
  label := by
    intro e _
    simp only [transportDeduction,transportUse]
    split
    · exact .inl rfl
    · exact .inr rfl
  fixed := fun _ h => loc_fixed h
  fresh := fun _ h => k.flag hu hv h
  positive := fun x h => by rw [(k.moves h).level pair.lev]; exact k.pos
  lower := by
    intro i hi m n
    have h := lev i hi
    rw [(k.moves m).level pair.lev,(k.moves n).level pair.lev] at h
    omega
  upper := by
    intro i hi m
    obtain ⟨fresh,zero⟩ := clean i hi (k.moves m)
    refine ⟨fresh,?_⟩
    intro e he eq
    by_contra ne
    have z : e.COLOUR = 0 := zero _ he eq
    have le := (plan_colour k z ne).2.level pair.lev
    have h := lev i hi
    have j := lev e he
    rw [eq] at j
    have j' := (k.moves m).level pair.lev
    omega
  idle := fun _ he => plan_idle a k he
  keep := fun _ _ => keep_record (movement pair bd)
  send := plan_send pair bd k

end DLDS.NonHamiltonicity.RulesAlone
