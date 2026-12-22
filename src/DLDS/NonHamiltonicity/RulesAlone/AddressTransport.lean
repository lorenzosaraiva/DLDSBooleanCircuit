import DLDS.NonHamiltonicity.RulesAlone.RouteAddresses

/-!
A compatible change of vertices and edges transports addresses. The proof follows the selected
edges and the recorded paths, including the case in which a path starts again at an ancestor.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.HorizontalCompressionInput Compression.Ancestry
open Flow Flow.Routes

structure Shift (g h : Graph) where
  f : Vertex → Vertex
  c : Deduction → Deduction
  moves : Vertex → Prop
  cover : EdgeMapProof.Cover g h f
  edges : EdgeMap g h f c
  label : ∀ e ∈ g.EDGES, (c e).DEPENDENCY = [] ∨ (c e).DEPENDENCY = e.DEPENDENCY
  fixed : ∀ x, (f x).COLLAPSED = false → f x = x
  fresh : ∀ x, moves x → x.COLLAPSED = false ∧ x.HYPOTHESIS = false ∧ (f x).COLLAPSED = true
  positive : ∀ x, moves x → 0 < x.LEVEL
  lower : ∀ i ∈ g.EDGES, moves i.START → ¬moves i.END
  upper : ∀ i ∈ g.EDGES, moves i.END → i.START.COLLAPSED = false ∧ ZeroAt g c i.START
  idle : ∀ e ∈ g.EDGES, ¬moves e.START → ¬moves e.END → e.COLOUR = 0 →
    (e.START.COLLAPSED = true ∨ Quiet g e.START) →
    (c e).COLOUR = 0 ∧ ((f e.START).COLLAPSED = true ∨ Quiet h (f e.START))
  keep : ∀ x es, ¬moves x → Recorded g x es → Recorded h (f x) (es.map c)
  send : ∀ i ∈ g.EDGES, ∀ e ∈ g.EDGES, i.END = e.START → moves e.START →
    ∀ es, (Quiet g e.START ∧ es = [] ∨ Recorded g e.START (e :: es)) →
      Recorded h (f i.START) (c i :: c e :: es.map c)

variable {g h : Graph} {t : ProofTree} {d : Graph}
  (a : Address (ndTreeToGraph t) g) (b : Shift g h)

def Address.Idle {d : Graph} (p : Address d g) (e : Deduction) : Prop :=
  (p.m e).COLOUR = 0 ∧ p.need e.END = [] ∧
    ((p.f e.START).COLLAPSED = true ∨ Quiet g (p.f e.START))

def Compatible : Prop :=
  ∀ e ∈ (ndTreeToGraph t).EDGES, a.need e.START = [] → ¬a.Idle e →
    ¬Quiet g (a.f e.START) → ZeroAt (ndTreeToGraph t) a.m e.START →
    ZeroAt (ndTreeToGraph t) (b.c ∘ a.m) e.START

theorem Recorded.present {x : Vertex} {es : List Deduction} (r : Recorded g x es) : ¬Quiet g x := by
  obtain ⟨z,_,hz⟩ := r
  exact fun no => no _ hz rfl

theorem Shift.collapsed (x : Vertex) (hx : x.COLLAPSED = true) :
    (b.f x).COLLAPSED = true := by
  cases eq : (b.f x).COLLAPSED
  · rw [b.fixed _ eq,hx] at eq; contradiction
  · rfl

theorem Shift.comp_zero {x : Vertex} (z : ZeroAt g b.c (a.f x)) :
    ZeroAt (ndTreeToGraph t) (b.c ∘ a.m) x := by
  intro e he eq
  obtain ⟨mem,⟨_,target⟩,_⟩ := a.images e he
  exact z _ mem (by rw [target,eq])

namespace Address

noncomputable def nextNeed (x : Vertex) : List Deduction := by
  classical
  exact if b.moves (a.f x) then
    match (ndTreeToGraph t).EDGES.find? (fun e => e.START == x) with
    | some e => b.c (a.m e) :: (a.need e.END).map b.c
    | none => []
  else (a.need x).map b.c

theorem fixed_need {x : Vertex} (h : ¬b.moves (a.f x)) :
    a.nextNeed b x = (a.need x).map b.c := by
  classical
  simp [nextNeed,h]

theorem moved_need {e : Deduction} (mem : e ∈ (ndTreeToGraph t).EDGES)
    (h : b.moves (a.f e.START)) :
    a.nextNeed b e.START = b.c (a.m e) :: (a.need e.END).map b.c := by
  classical
  unfold nextNeed
  rw [if_pos h]
  cases r : (ndTreeToGraph t).EDGES.find? (fun i => i.START == e.START) with
  | none =>
    have no := List.find?_eq_none.mp r e mem
    simp at no
  | some i =>
    have eq := First.tree_outgoing_unique t i e (List.mem_of_find?_eq_some r) mem
      (by have z := List.find?_some r; exact beq_iff_eq.mp z)
    rw [eq]

theorem active_next (x : Vertex) (hx : x ∈ (ndTreeToGraph t).NODES)
    (yes : a.nextNeed b x ≠ []) : (b.f (a.f x)).COLLAPSED = true ∧ x.HYPOTHESIS = false := by
  by_cases act : b.moves (a.f x)
  · obtain ⟨_,derived,collapsed⟩ := b.fresh _ act
    exact ⟨collapsed,Bool.eq_false_iff.mpr (fun hyp =>
      (Ne.symm Bool.false_ne_true) ((a.cover.hyp x hyp).symm.trans derived))⟩
  · rw [a.fixed_need b act] at yes
    obtain ⟨flag,der⟩ := a.active _ hx (by intro no; rw [no] at yes; exact yes rfl)
    exact ⟨b.collapsed _ flag,der⟩

theorem fresh_nil {x : Vertex} (hx : x ∈ (ndTreeToGraph t).NODES)
    (flag : (a.f x).COLLAPSED = false) : a.need x = [] := by
  by_contra nonempty
  exact (Ne.symm Bool.false_ne_true) ((a.active _ hx nonempty).1.symm.trans flag)

theorem upper_word {x : Vertex} (hx : x ∈ (ndTreeToGraph t).NODES)
    (pos : 0 < x.LEVEL) (move : b.moves (a.f x)) {i : Deduction}
    (hi : i ∈ g.EDGES) (endAt : i.END = a.f x) :
    Recorded h (b.f i.START) (b.c i :: a.nextNeed b x) := by
  have fresh := (b.fresh _ move).1
  rcases encodeNDTreeAt_node_root_or_starts_edge t 0 1 x hx with eq|⟨e,he,es⟩
  · rw [eq,encodeNDTreeAt_root_level] at pos; omega
  change e ∈ (ndTreeToGraph t).EDGES at he
  subst x
  rw [a.moved_need b he move]
  obtain ⟨here,⟨source,_⟩,_⟩ := a.images e he
  apply b.send i hi _ here (endAt.trans source.symm) (by rwa [source])
  rw [source]
  rcases a.link e he with eq|⟨_,plain|record⟩
  · rw [a.fresh_nil (encodeNDTreeAt_edges_attached _ _ _ e he).1 fresh] at eq
    contradiction
  · exact .inl ⟨plain.2.2.resolve_left (by simp [fresh]),plain.2.1⟩
  · exact .inr record.1

end Address

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.HorizontalCompressionInput Compression.Ancestry Compression.SharingFamily
open Flow Flow.Routes

variable {g h : Graph} {t : ProofTree}
  (a : Address (ndTreeToGraph t) g) (b : Shift g h)

theorem Address.next_link (ok : Compatible a b) (i : Deduction) (hi : i ∈ (ndTreeToGraph t).EDGES) :
    a.nextNeed b i.START = b.c (a.m i) :: a.nextNeed b i.END ∨
    (a.nextNeed b i.START = [] ∧
      (((b.c (a.m i)).COLOUR = 0 ∧ a.nextNeed b i.END = [] ∧
        ((b.f (a.f i.START)).COLLAPSED = true ∨ Quiet h (b.f (a.f i.START)))) ∨
       (Recorded h (b.f (a.f i.START)) (b.c (a.m i) :: a.nextNeed b i.END) ∧
        ZeroAt (ndTreeToGraph t) (b.c ∘ a.m) i.START))) := by
  obtain ⟨src,tgt⟩ := encodeNDTreeAt_edges_attached t 0 1 _ hi
  obtain ⟨mem,⟨start,finish⟩,_⟩ := a.images i hi
  by_cases ms : b.moves (a.f i.START)
  · have endFixed : ¬ b.moves (a.f i.END) := by
      rw [← finish]
      exact b.lower _ mem (by rwa [start])
    exact .inl (by rw [a.moved_need b hi ms,a.fixed_need b endFixed])
  rw [a.fixed_need b ms]
  by_cases mt : b.moves (a.f i.END)
  · have hiPos := b.positive _ mt
    rw [a.cover.level] at hiPos
    have upper := b.upper _ mem (by rwa [finish])
    rw [start] at upper
    rw [a.fresh_nil src upper.1]
    refine .inr ⟨rfl,.inr ⟨?_,Shift.comp_zero a b upper.2⟩⟩
    rw [← start]
    exact a.upper_word b tgt hiPos mt mem finish
  rw [a.fixed_need b mt]
  rcases a.link i hi with eq|⟨nil,plain|⟨record,inputs⟩⟩
  · exact .inl (by rw [eq]; rfl)
  · obtain ⟨zero,empty,ready⟩ := plain
    have kept := b.idle _ mem (by rwa [start]) (by rwa [finish]) zero (by rwa [start])
    rw [start] at kept
    exact .inr ⟨by rw [nil];rfl,.inl ⟨kept.1,by rw [empty];rfl,kept.2⟩⟩
  · by_cases idle : a.Idle i
    · obtain ⟨zero,empty,ready⟩ := idle
      have kept := b.idle _ mem (by rwa [start]) (by rwa [finish]) zero (by rwa [start])
      rw [start] at kept
      exact .inr ⟨by rw [nil];rfl,.inl ⟨kept.1,by rw [empty];rfl,kept.2⟩⟩
    · exact .inr ⟨by rw [nil];rfl,.inr ⟨b.keep _ _ ms record,ok i hi nil idle record.present inputs⟩⟩

noncomputable def Address.advance (ok : Compatible a b) : Address (ndTreeToGraph t) h where
  f := b.f ∘ a.f
  m := b.c ∘ a.m
  need := a.nextNeed b
  cover := a.cover.chain b.cover
  images := by
    intro e he
    obtain ⟨mem,⟨src,tgt⟩,dep⟩ := a.images _ he
    refine ⟨b.edges.member _ mem,⟨(b.edges.start _).trans (congrArg b.f src),
      (b.edges.finish _).trans (congrArg b.f tgt)⟩,?_⟩
    rcases b.label _ mem with empty|old
    · exact .inl empty
    · exact dep.imp (old.trans ·) (old.trans ·)
  fixed := by
    intro x hx fresh
    have same := b.fixed _ fresh
    change (b.f (a.f x)).COLLAPSED = false at fresh
    rw [same] at fresh
    exact same.trans (a.fixed _ hx fresh)
  active := a.active_next b
  link := a.next_link b ok

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.MixedEliminationContraction
open Flow Flow.Routes Flow.AuthorizedColourWalk

variable {g h : Graph} {x z u v : Vertex} {es : List Deduction}
  {f : Vertex → Vertex} {c : Deduction → Deduction} {p : Contraction.Plan}

theorem Along.walk (w : Along g x es z) : Walk g x (colours es) z := by
  induction w with
  | stop x => exact .nil _
  | step he _ ih => exact .cons he ih

theorem Along.map (w : Along g x es z) (m : EdgeMap g h f c) :
    Along h (f x) (es.map c) (f z) := by
  induction w with
  | stop x => exact .stop _
  | @step i is y he _ ih =>
    rw [List.map_cons,← m.start]
    exact .step (m.member i he) (by rw [m.finish]; exact ih)

theorem Along.image (w : Along g x es z) (change : Deduction → Deduction) :
    colours (es.map change) ∈ images g change x (colours es) z := by
  induction w with
  | stop x => simp [images,colours]
  | @step i is y mem _ ih =>
    change _ ∈ images _ _ _ (i.COLOUR :: colours is) y
    rw [images]
    exact List.mem_flatMap.mpr ⟨i,List.mem_filter.mpr ⟨mem,by simp⟩,
      List.mem_map.mpr ⟨_,ih,rfl⟩⟩

theorem Along.words (w : Along g x es z) (change : Deduction → Deduction) :
    colours (es.map change) ∈ Ancestry.words g change (Ancestral.path z x (colours es)) := by
  rw [Ancestry.words_eq (a:=Ancestral.path z x (colours es)) w.walk]
  exact w.image change

def Moving (u v : Vertex) (p : Contraction.Plan) (x : Vertex) : Prop :=
  x = v ∨ (x = u ∧ p.leftKind ≠ .extended)

theorem keep_record (m : EdgeMap g (deductionGraph g u v p) (location u v) (transportDeduction u v p))
    (stay : ¬ Moving u v p x) (old : Recorded g x es) :
    Recorded (deductionGraph g u v p) (location u v x) (es.map (transportDeduction u v p)) := by
  obtain ⟨z,w,hz⟩ := old
  refine ⟨_,w.map m,List.mem_eraseDups.mpr (List.mem_append_left _ (List.mem_append_left _ ?_))⟩
  apply List.mem_flatMap.mpr
  refine ⟨_,List.mem_filter.mpr ⟨hz,?_⟩,List.mem_map.mpr ⟨_,w.words _,rfl⟩⟩
  have ne : x ≠ v := fun e => stay (.inl e)
  have ext : p.leftKind = .extended ∨ x ≠ u :=
    or_iff_not_imp_left.mpr (fun neq eq => stay (.inr ⟨eq,neq⟩))
  simpa [ne] using ext

theorem quiet_empty (q : Quiet g x) : arriving g x = [] := by
  apply List.filter_eq_nil_iff.mpr
  intro a ha
  simp [q _ ha]

theorem push_side {kind : Contraction.Kind} (der : kind ≠ .extended ∧ kind ≠ .hypothesis)
    (m : EdgeMap g h f c) (sub : ∀ a ∈ side g f c x kind, a ∈ h.PATHS)
    {i e : Deduction} (hi : i ∈ g.EDGES) (he : e ∈ g.EDGES)
    (atIn : i.END = x) (atOut : e.START = x)
    (ready : Quiet g x ∧ es = [] ∨ Recorded g x (e :: es)) :
    Recorded h (f i.START) (c i :: c e :: es.map c) := by
  have incomingMem : i ∈ incoming g x := List.mem_filter.mpr ⟨hi,by simp [atIn]⟩
  have outgoingMem := (Fan.outgoing_member _ _ _).mpr ⟨he,atOut⟩
  have introRecord (y : Vertex) (w : Along g x (e :: es) y)
      (mem : Ancestral.path (f y) (f i.START) (colours (c i :: c e :: es.map c)) ∈ side g f c x kind) :
      Recorded h (f i.START) (c i :: c e :: es.map c) := by
    refine ⟨f y,?_,sub _ mem⟩
    have walk := w.map m
    rw [← m.start]
    exact .step (m.member i hi) (by rw [m.finish,atIn]; exact walk)
  rcases ready with ⟨quiet,rfl⟩|⟨y,walk,found⟩
  · apply introRecord e.END (by rw [← atOut]; exact .step he (.stop _))
    simp only [side,beq_eq_false_iff_ne.mpr der.1,beq_eq_false_iff_ne.mpr der.2,
      quiet_empty quiet,List.isEmpty_nil,Bool.false_eq_true,if_false,if_true]
    exact List.mem_flatMap.mpr ⟨i,incomingMem,List.mem_map.mpr ⟨e,outgoingMem,rfl⟩⟩
  · apply introRecord y walk
    have arr : Ancestral.path y x (colours (e :: es)) ∈ arriving g x :=
      List.mem_filter.mpr ⟨found,by simp⟩
    have no := List.ne_nil_of_mem arr
    simp only [side,beq_eq_false_iff_ne.mpr der.1,beq_eq_false_iff_ne.mpr der.2,
      List.isEmpty_iff,no,Bool.false_eq_true,if_false]
    exact List.mem_flatMap.mpr ⟨_,arr,List.mem_flatMap.mpr
      ⟨i,incomingMem,List.mem_map.mpr ⟨_,walk.words c,rfl⟩⟩⟩

end DLDS.NonHamiltonicity.RulesAlone
