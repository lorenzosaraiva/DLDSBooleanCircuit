import DLDS.NonHamiltonicity.RulesAlone.ConsumerAlignment

/-!
A side input that needs an address has a matching peer. Preserving this condition makes the
address map compatible with the next selected pair in the first phase.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open NonHamiltonicity.GraphProof Flow

structure AtLevel {g h : Graph} (u v : Vertex) (b : Shift g h) : Prop where
  loc : b.f = location u v
  moved : ∀ x, b.moves x → x = u ∨ x = v
  colour : ∀ e ∈ g.EDGES, e.COLOUR = 0 → (b.c e).COLOUR ≠ 0 →
    e.START.FORMULA = result ∧ e.START.LEVEL = u.LEVEL ∧ u.FORMULA = result
  fresh : ∀ x, x.COLLAPSED = false → ¬b.moves x → x.FORMULA ≠ result →
    ¬Quiet g x → (b.f x).COLLAPSED = false

variable {n k : Nat} {s z : State} {u v x : Vertex} {t : ProofTree} {g h : Graph}
  {p : Contraction.Plan} {q : Fan.Plan} {a : Adaptive.Action s}

theorem plan_level (prior : Address (ndTreeToGraph t) s.graph)
    (pair : EdgeMapProof.Pair s.graph u v) (bd : EdgeMapProof.Boundary s.graph u v p) (kinds : Kinds u v p)
    (hu : u.HYPOTHESIS = false) (hv : v.HYPOTHESIS = false) (levels : UnitLevels s.graph)
    (clean : CleanInputs s.graph u v)
    (common : u.FORMULA ≠ result → p.edgeCase = true) :
    AtLevel u v (deduction_shift prior pair bd kinds hu hv levels clean) := by
  refine ⟨rfl,?_,?_,?_⟩
  · rintro x (rfl|⟨rfl,_⟩)
    · right;rfl
    · left;rfl
  · intro i _ zero nonzero
    obtain ⟨mode,atSrc⟩ := plan_colour kinds zero nonzero
    have eq : u.FORMULA = result := by
      by_contra n
      rw [common n] at mode;contradiction
    exact ⟨by rcases atSrc with same|⟨same,_⟩ <;> rw [same] <;> first | exact eq | exact pair.form.symm.trans eq,
      atSrc.level pair.lev,eq⟩
  · intro x fresh stay _ _
    have nv : x ≠ v := fun eq => stay (.inl eq)
    have nu : x ≠ u := by
      intro eq
      subst x
      have info := kinds.left
      simp only [fresh,Bool.false_eq_true,if_false] at info
      exact stay (.inr ⟨rfl,info.1⟩)
    change (location u v x).COLLAPSED = false
    simpa [location_point,nv,nu] using fresh

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open NonHamiltonicity.GraphProof Flow

variable {n k : Nat} {s : State} {u v x : Vertex} {t : ProofTree} {g h : Graph}
  {e i : Deduction} {a : Address (ndTreeToGraph t) g} {b : Shift g h}

theorem Address.needs_record (he : e ∈ (ndTreeToGraph t).EDGES) (none : a.need e.START = [])
    (active : ¬a.Idle e) : ¬Quiet g (a.f e.START) := by
  rcases a.link _ he with linked|⟨_,idle|⟨r,_⟩⟩
  · rw [none] at linked;contradiction
  · exact (active idle).elim
  · exact r.present

theorem AtLevel.compatible {a : Address (ndTreeToGraph t) s.graph} {b : Shift s.graph h}
    (level : AtLevel u v b) (sc : Scheme t n k) (past : Reach t s)
    (hp : (u,v) ∈ pending .mue s.graph) (low : LowEnough n s.graph u) (guard : Protected n k a) :
    Compatible a b := by
  intro e he none active _ zero i hi dest
  obtain ⟨here,⟨start,finish⟩,_⟩ := a.images i hi
  by_contra nonzero
  obtain ⟨isQ,atLevel,elevated⟩ := level.colour _ here (zero _ hi dest) nonzero
  rw [start,a.cover.form] at isQ
  rw [start,a.cover.level] at atLevel
  have hiPos := sc.level past hp
  have wf := (Flow.tree_valid t (generated_tree_properties sc.1).1 (generated_tree_properties sc.1).2.1).1
  have ht := domain_levels _ wf i hi
  rw [dest] at ht
  have derived := FeedTarget sc.1 (s:=Compression.initial t) .start hi
  rw [dest] at derived
  have fromQ : i.START.HYPOTHESIS = false := by
    apply Bool.eq_false_iff.mpr
    intro hyp
    have flag : (a.m i).START.HYPOTHESIS = true := by rw [start];exact a.cover.hyp _ hyp
    obtain ⟨hu,hv,_,lv,form⟩ := pending_pair _ _ _ _ hp
    obtain ⟨no,_⟩ := no_mue_hypothesis sc.1 past hp
    exact Bool.false_ne_true (no.symm.trans (family_separated sc.1 past _
      (domain_endpoints _ (formed_replay sc.1 past) _ here).1 flag _ hu
      (by rwa [start,a.cover.level]) (by rw [start,a.cover.form,isQ,elevated])).1)
  have parent := (sc.initial.uses _ hi (by omega) fromQ).sided isQ
  rw [dest] at parent
  have peer := (guard e he (by omega) derived parent none active).2
  rw [dest] at finish
  rw [← finish] at peer
  exact low.unique (x:=(a.m i).END) (by rw [finish,a.cover.form];exact .inr (.inl parent)) (domain_endpoints _ (formed_replay sc.1 past) _ here).2
    (FeedTarget sc.1 past here) (by rw [finish,a.cover.level];omega) peer

theorem AtLevel.peer (level : AtLevel u v b) (old : Peer g x)
    (fresh : (b.f x).COLLAPSED = false) : Peer h (b.f x) := by
  obtain ⟨y,hy,ne,lev,form⟩ := old
  refine ⟨_,b.cover.nodes _ hy,?_,by rw [b.cover.level,b.cover.level,lev],
    by rw [b.cover.form,b.cover.form,form]⟩
  rw [level.loc] at fresh ⊢
  exact fun eq => ne (loc_inj fresh eq.symm).symm

theorem new_peer {a : Address (ndTreeToGraph t) s.graph} {b : Shift s.graph h}
    (sc : Scheme t n k) (past : Reach t s)
    (hp : (u,v) ∈ pending .mue s.graph) (level : AtLevel u v b)
    (he : e ∈ (ndTreeToGraph t).EDGES) (derived : e.START.HYPOTHESIS = false)
    (side : Side n e.START.FORMULA) (move : b.moves (a.f e.END)) : Peer s.graph (a.f e.START) := by
  obtain ⟨hu,hv,ne,lev,form⟩ := pending_pair _ _ _ _ hp
  obtain ⟨nu,nv⟩ := no_mue_hypothesis sc.1 past hp
  have high := sc.level past hp
  have peer : ∃ y ∈ s.graph.NODES, a.f e.END ≠ y ∧ (a.f e.END).LEVEL = y.LEVEL ∧
      (a.f e.END).FORMULA = y.FORMULA ∧ y.HYPOTHESIS = false ∧ k < y.LEVEL := by
    rcases level.moved _ move with l|r
    · rw [l];exact ⟨_,hv,ne,lev,form,nv,by omega⟩
    · rw [r];exact ⟨_,hu,ne.symm,lev.symm,form.symm,nu,high⟩
  obtain ⟨y,hy,diff,eq,resultHead,flag,bound⟩ := peer
  rw [a.cover.level] at eq
  rw [a.cover.form] at resultHead
  have lev0 := domain_levels _ (Flow.tree_valid t (generated_tree_properties sc.1).1 (generated_tree_properties sc.1).2.1).1 _ he
  obtain ⟨r,j,small,endform,which⟩ := (sc.initial.uses _ he (by omega) derived).side_part side
  obtain ⟨f,hf,atY,minor⟩ := (sc.grammar past).parts y hy (by omega) flag r j small (resultHead.symm.trans endform)
  have wf := formed_replay sc.1 past
  have ht := domain_levels _ wf _ hf
  obtain ⟨mem,⟨start,finish⟩,_⟩ := a.images _ he
  refine ⟨_,(domain_endpoints _ wf _ hf).1,?_,?_,by rw [a.cover.form,minor,which]⟩
  · intro same
    have fresh := (b.upper _ mem (by rwa [finish])).1
    have ends := a.outgoing hf mem (same.symm.trans start.symm) fresh
    exact diff (finish.symm.trans (ends.symm.trans atY))
  · rw [atY] at ht; rw [a.cover.level];omega

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open NonHamiltonicity.GraphProof Flow

variable {n k : Nat} {s : State} {u v : Vertex} {t : ProofTree} {h : Graph}
  {a : Address (ndTreeToGraph t) s.graph} {b : Shift s.graph h}

theorem Protected.advance (guard : Protected n k a) (sc : Scheme t n k) (past : Reach t s)
    (hp : (u,v) ∈ pending .mue s.graph) (level : AtLevel u v b) (ok : Compatible a b) :
    Protected n k (a.advance b ok) := by
  intro e he hi der side none active
  change a.nextNeed b e.START = [] at none
  have stay : ¬b.moves (a.f e.START) := by
    intro move; rw [a.moved_need b he move] at none; contradiction
  rw [a.fixed_need b stay] at none
  have oldNil := List.map_eq_nil_iff.mp none
  obtain ⟨mem,⟨start,finish⟩,_⟩ := a.images _ he
  suffices (b.f (a.f e.START)).COLLAPSED = false ∧ Peer s.graph (a.f e.START) from
    ⟨this.1,level.peer this.2 this.1⟩
  by_cases move : b.moves (a.f e.END)
  · have upper := (b.upper _ mem (by rwa [finish])).1
    rw [start] at upper
    have lev := (pending_pair _ _ _ _ hp).2.2.2.1
    have ht := domain_levels _ (formed_replay sc.1 past) _ mem
    rw [start,finish] at ht
    have lo : (a.f e.END).LEVEL = u.LEVEL := by
      rcases level.moved _ move with l|r
      · rw [l]
      · rw [r,lev]
    have nu : a.f e.START ≠ u := fun z => by rw [z] at ht; omega
    have nv : a.f e.START ≠ v := fun z => by rw [z] at ht; omega
    refine ⟨?_,new_peer sc past hp level he der side move⟩
    simpa [level.loc,location_point,nu,nv] using upper
  · have nonidle : ¬a.Idle e := by
      rintro ⟨zero,empty,ready⟩
      have kept := b.idle _ mem (by rwa [start]) (by rwa [finish]) zero (by rwa [start])
      rw [start] at kept
      apply active
      refine ⟨kept.1,?_,kept.2⟩
      change a.nextNeed b e.END = []
      rw [a.fixed_need b move,empty];rfl
    obtain ⟨fresh,peer⟩ := guard e he hi der side oldNil nonidle
    exact ⟨level.fresh _ fresh stay (by rw [a.cover.form];exact side.ne)
      (Address.needs_record he oldNil nonidle),peer⟩

theorem guarded_start (t : ProofTree) (n k : Nat) : Guarded t n k (Compression.initial t) := by
  let a : Address (ndTreeToGraph t) (Compression.initial t).graph :=
    ⟨id,id,fun _ => [],
    ⟨⟨fun _ h => h,fun _ => rfl,fun _ => rfl,fun _ h => h⟩,
      fun e he => ⟨_,he,⟨rfl,rfl⟩,.inr rfl⟩,fun e he => ⟨_,he,rfl,rfl⟩⟩,
    fun e he => ⟨he,⟨rfl,rfl⟩,.inr rfl⟩,fun _ _ _ => rfl,
    fun _ _ h => (h rfl).elim,fun e he => .inr ⟨rfl,.inl
      ⟨ndTreeToGraph_edges_colour_zero t e he,rfl,.inr
        (fun _ h => (List.not_mem_nil h).elim)⟩⟩⟩
  exact ⟨.start,a,fun e he _ _ _ _ no => (no ⟨ndTreeToGraph_edges_colour_zero t e he,rfl,
      .inr (fun _ h => (List.not_mem_nil h).elim)⟩).elim⟩

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open NonHamiltonicity NonHamiltonicity.HamiltonianContext.Positional

def firstStage (t : ProofTree) : Compression.Result :=
  DistinctUses.scanWith .mue (rulesStep .mue) (Compression.initial t) []
    (pending .mue (Compression.initial t).graph)

end DLDS.NonHamiltonicity.RulesAlone
