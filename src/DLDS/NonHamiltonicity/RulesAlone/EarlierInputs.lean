import DLDS.NonHamiltonicity.RulesAlone.FanEdges

/-!
A quiet input into a collapsed result has an earlier peer. At other targets the corresponding
input is unique, and contraction preserves both properties.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction NonHamiltonicity.GraphProof
open Flow Flow.Semantic Flow.Routes

def Earlier (g : Graph) (x : Vertex) : Prop :=
  ∃ w ∈ g.NODES, w.LEVEL = x.LEVEL ∧ w.FORMULA = x.FORMULA ∧ w.NUMBER < x.NUMBER

variable {t : ProofTree} {n k : Nat} {s : State} {u v : Vertex} {i : Deduction}
  {g h : Graph} {x : Vertex}

theorem earlier_input (sc : Scheme t n k) (index : Indexed n k (ndTreeToGraph t))
    (past : Reach t s) (nums : (s.graph.NODES.map Vertex.NUMBER).Nodup) (hp : (u,v) ∈ pending .mue s.graph) (lt : u.NUMBER < v.NUMBER)
    (cert : Address (ndTreeToGraph t) s.graph) (mono : OrderedImages n cert)
    (hi : i ∈ s.graph.EDGES) (endV : i.END = v) (fresh : v.COLLAPSED = false)
    (q : v.FORMULA = result) (ci : Core n i.START.FORMULA) (fi : i.START.COLLAPSED = false)
    (di : i.START.HYPOTHESIS = false)
    (shared : ∃ e ∈ outgoing s.graph u, ∃ r ∈ outgoing s.graph v, e.END = r.END) :
    Earlier s.graph i.START := by
  obtain ⟨_,_,_,level,form⟩ := pending_pair _ _ _ _ hp
  have low := sc.level past hp
  have der := (no_mue_hypothesis sc.1 past hp).2
  obtain ⟨l,hl,d,hd,eq⟩ := shared
  obtain ⟨lm,ls⟩ := (Fan.outgoing_member _ _ _).mp hl
  obtain ⟨dm,ds⟩ := (Fan.outgoing_member _ _ _).mp hd
  obtain ⟨e,he,sa,ea⟩ := cert.cover.back _ lm
  obtain ⟨r,hr,sb,eb⟩ := cert.cover.back _ dm
  obtain ⟨j,hj,sj,ej⟩ := cert.cover.back _ hi
  have atV := ds.symm.trans sb
  have atU := ls.symm.trans sa
  have ma := (encodeNDTreeAt_edges_attached t 0 1 _ he).1
  have mb := (encodeNDTreeAt_edges_attached t 0 1 _ hr).1
  have mj := encodeNDTreeAt_edges_attached t 0 1 _ hj
  have rv := cert.fixed _ mb (by rwa [← atV])
  have jv := cert.fixed _ mj.2 (by rwa [← ej,endV])
  have old : i.START = j.START := sj.trans (cert.fixed _ mj.1 (by rwa [← sj]))
  have hit : j.END = r.START := jv.symm.trans (ej.symm.trans (endV.trans (atV.trans rv)))
  rw [atU,atV] at level form lt
  rw [cert.cover.level,cert.cover.level] at level
  rw [cert.cover.form,cert.cover.form] at form
  rw [atU,cert.cover.level] at low
  rw [atV,rv] at q der
  have le : e.START.NUMBER < r.START.NUMBER := Nat.lt_of_not_ge fun ge =>
    Nat.not_le_of_gt lt (mono _ mb _ ma (.inl q) level.symm form.symm ge)
  have same : e.END.FORMULA = r.END.FORMULA := by
    rw [ea,eb] at eq
    rw [←cert.cover.form e.END,eq,cert.cover.form]
  rw [old] at ci di ⊢
  obtain ⟨w,hw,dest,matchF,before⟩ := index.sibling sc he hr hj hit low level le
    (form.trans q) q der same ci di
  have mw := (encodeNDTreeAt_edges_attached t 0 1 _ hw).1
  have sameL : w.START.LEVEL = j.START.LEVEL := by
    have a := encodeNDTreeAt_edges_leveled t 0 1 _ hw
    have b := encodeNDTreeAt_edges_leveled t 0 1 _ hj
    rw [dest,level] at a;rw [hit] at b;omega
  refine ⟨_,cert.cover.nodes _ mw,by rw [cert.cover.level,sameL],by rw [cert.cover.form,matchF],?_⟩
  have weak := mono _ mw _ mj.1 (by rwa [matchF]) sameL matchF before.le
  have fixed := cert.fixed _ mj.1 (by rwa [← sj])
  apply lt_of_le_of_ne (weak.trans (le_of_eq (congrArg Vertex.NUMBER fixed)))
  intro number
  rw [old] at fi
  by_cases flag : (cert.f w.START).COLLAPSED = false
  · rw [cert.fixed _ mw flag] at number
    omega
  · have right := cert.cover.nodes _ mj.1
    rw [fixed] at right
    have sameX := List.inj_on_of_nodup_map (show (s.graph.NODES.map Vertex.NUMBER).Nodup from nums)
      (cert.cover.nodes _ mw) right number
    exact flag (by rw [sameX,fi])

theorem Earlier.move (before : Earlier g x) (b : Shift g h)
    (loc : b.f = location u v) (lt : u.NUMBER < v.NUMBER) (flag : (b.f x).COLLAPSED = false) :
    Earlier h (b.f x) := by
  obtain ⟨w,hw,lev,form,lt'⟩ := before
  refine ⟨_,b.cover.nodes _ hw,by rw [b.cover.level,b.cover.level,lev],
    by rw [b.cover.form,b.cover.form,form],?_⟩
  rw [b.fixed x flag,loc]
  exact lt_of_le_of_lt (location_bound lt _) lt'

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction NonHamiltonicity.GraphProof
open Flow Flow.Semantic Flow.Routes

structure QuietInput (n : Nat) (g : Graph) (i : Deduction) : Prop where
  mem : i ∈ g.EDGES
  key : Core n i.START.FORMULA
  derived : i.START.HYPOTHESIS = false
  fresh : i.START.COLLAPSED = false
  quiet : Quiet g i.START
  flag : i.END.COLLAPSED = true

structure InputContext (n : Nat) (g : Graph) : Prop where
  earlier : ∀ i, QuietInput n g i → i.END.FORMULA = result → Earlier g i.START
  live : ∀ i, QuietInput n g i → i.END.FORMULA ≠ result → ¬Quiet g i.END
  rare : ∀ i, QuietInput n g i → i.END.FORMULA ≠ result → ∀ j, QuietInput n g j →
    i.END = j.END → i.START.FORMULA = j.START.FORMULA → i.START = j.START

variable {t : ProofTree} {n k : Nat} {s : State} {u v x y : Vertex} {i j : Deduction}
  {g h : Graph} {b : Shift g h}

structure QuietPreimage (n : Nat) (b : Shift g h) (i : Deduction) : Prop where
  mem : i ∈ g.EDGES
  key : Core n i.START.FORMULA
  derived : i.START.HYPOTHESIS = false
  fresh : (b.f i.START).COLLAPSED = false
  quiet : Quiet g i.START
  flag : (b.f i.END).COLLAPSED = true
  stay : ¬b.moves i.END

theorem QuietInput.pull (gap : QuietInput n h i) (real : Realized g) (cert : Address (ndTreeToGraph t) g)
    (b : Shift g h) : ∃ j, QuietPreimage n b j ∧ i.START = b.f j.START ∧ i.END = b.f j.END := by
  obtain ⟨j,hj,src,dest⟩ := b.cover.back _ gap.mem
  obtain ⟨_,key,der,fresh,quiet,flag⟩ := gap
  rw [src] at key der fresh quiet
  rw [dest] at flag
  have stay : ¬b.moves j.START := fun mv => by
    rw [(b.fresh _ mv).2.2] at fresh;contradiction
  rw [b.fixed _ fresh] at key der
  exact ⟨_,⟨hj,key,der,fresh,Classical.byContradiction (fun no => b.retains real stay no quiet),
    flag,fun mv => wake_input cert b hj mv quiet⟩,src,dest⟩

theorem QuietPreimage.old (a : QuietPreimage n b i) (flag : i.END.COLLAPSED = true) : QuietInput n g i :=
  ⟨a.mem,a.key,a.derived,by have f := a.fresh;rwa [b.fixed _ f] at f,a.quiet,flag⟩

theorem QuietPreimage.distinct (a : QuietPreimage n b i) (d : QuietPreimage n b j)
    (eff : Effect u v b) (old : InputContext n g)
    (diff : i.END.FORMULA ≠ result) (eq : i.END = u) (eq' : j.END = v)
    (fv : v.COLLAPSED = false) : False := by
  obtain ⟨_,uc,_,quiet,_⟩ := eff.special j.END (by rwa [eq']) d.flag d.stay
  rw [eq] at diff
  have active := old.live _ (a.old (by rwa [eq])) (by rwa [eq])
  rw [eq] at active
  exact active (quiet diff)

theorem loc_either (nums : (g.NODES.map Vertex.NUMBER).Nodup)
    (pair : EdgeMapProof.Pair g u v) (hx : x ∈ g.NODES)
    (eq : location u v x = Contraction.replacement u v) : x = u ∨ x = v := by
  rw [location_point] at eq
  split at eq
  · assumption
  · exact .inl (List.inj_on_of_nodup_map nums hx pair.hu (show x.NUMBER = (Contraction.replacement u v).NUMBER from congrArg Vertex.NUMBER eq))

theorem loc_cases (nums : (g.NODES.map Vertex.NUMBER).Nodup)
    (pair : EdgeMapProof.Pair g u v) (hx : x ∈ g.NODES) (hy : y ∈ g.NODES)
    (eq : location u v x = location u v y) :
    x = y ∨ (x = u ∧ y = v) ∨ (x = v ∧ y = u) := by
  by_cases same : location u v y = Contraction.replacement u v
  · have a := loc_either nums pair hx (eq.trans same)
    have d := loc_either nums pair hy same
    grind
  · have ne : location u v x ≠ Contraction.replacement u v := by rwa [eq]
    simp only [location_point] at same ne eq
    split at same <;> split at ne <;> grind

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction NonHamiltonicity.GraphProof
open Flow Flow.Semantic Flow.Routes

variable {t : ProofTree} {n k : Nat} {s : State} {u v : Vertex} {h : Graph} {b : Shift s.graph h}

theorem InputContext.move (old : InputContext n s.graph) (sc : Scheme t n k)
    (index : Indexed n k (ndTreeToGraph t)) (past : Reach t s)
    (ports : BasePorts s.graph k) (inc : Increasing s.graph) (fvAll : v.COLLAPSED = false)
    (cert : Address (ndTreeToGraph t) s.graph) (mono : OrderedImages n cert)
    (hp : (u,v) ∈ pending .mue s.graph) (eff : Effect u v b) : InputContext n h := by
  obtain ⟨hu,_,ne,lev,form⟩ := pending_pair _ _ _ _ hp
  have pair : EdgeMapProof.Pair s.graph u v := ⟨hu,ne,lev,form⟩
  have raw := (List.mem_filter.mp (List.mem_mergeSort.mp hp)).1
  have lt := number_lt_of_pair inc raw
  have wf := formed_replay sc.1 past
  have real : Realized s.graph := by
    obtain ⟨w,c,ctx,z,eq,_⟩ := generated_tree_properties sc.1
    exact (frame_of_reach eq w c past).walks
  constructor
  · intro i gap q
    obtain ⟨j,a,src,dest⟩ := gap.pull real cert b
    rw [dest,b.cover.form] at q
    rw [src]
    apply Earlier.move _ b eff.level.loc lt a.fresh
    cases flag : j.END.COLLAPSED with
    | true => exact old.earlier _ (a.old flag) q
    | false =>
      obtain ⟨atV,_,_,_,share⟩ := eff.special j.END flag a.flag a.stay
      exact earlier_input sc index past ports.numbers hp lt cert mono a.mem atV
        (by rwa [←atV]) (by rwa [←atV]) a.key
        (by have f := a.fresh;rwa [b.fixed _ f] at f) a.derived share
  · intro i gap diff
    obtain ⟨j,a,_,dest⟩ := gap.pull real cert b
    rw [dest,b.cover.form] at diff
    rw [dest]
    cases flag : j.END.COLLAPSED with
    | true => exact b.retains real a.stay (old.live _ (a.old flag) diff)
    | false =>
      obtain ⟨atV,_,live,_⟩ := eff.special j.END flag a.flag a.stay
      rwa [atV]
  · intro i gap diff r other endEq formEq
    obtain ⟨j,a,src,dest⟩ := gap.pull real cert b
    obtain ⟨l,d,ls,le⟩ := other.pull real cert b
    rw [dest,b.cover.form] at diff
    rw [src,ls,b.cover.form,b.cover.form] at formEq
    rw [dest,le,eff.level.loc] at endEq
    have hj := (domain_endpoints _ wf _ a.mem).2
    have hl := (domain_endpoints _ wf _ d.mem).2
    rw [src,ls]
    rcases loc_cases ports.numbers pair hj hl endEq with same|⟨p,q⟩|⟨p,q⟩
    · apply congrArg b.f
      cases flag : j.END.COLLAPSED with
      | true => exact old.rare _ (a.old flag) diff _ (d.old (by rwa [←same])) same formEq
      | false =>
        exact congrArg Deduction.START (ports.inputs hj flag (FeedTarget sc.1 past a.mem)
          a.mem d.mem rfl same.symm formEq)
    · exact (a.distinct d eff old diff p q fvAll).elim
    · exact (d.distinct a eff old (by rw [q,form,←p];exact diff) q p fvAll).elim

end DLDS.NonHamiltonicity.RulesAlone
