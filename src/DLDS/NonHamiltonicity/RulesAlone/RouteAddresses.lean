import DLDS.Flow.ValidityResults
import DLDS.NonHamiltonicity.RulesAlone.RouteTransfer

/-!
An address records a path of deductions for each original vertex. Reading the colors along
that path transports a route to the current graph and supplies a root witness.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.HorizontalCompressionInput
open Flow Flow.Routes Flow.ProductionFlow Flow.ProductionRows Flow.DerivedProductions

inductive Along (g : Graph) : Vertex → List Deduction → Vertex → Prop where
  | stop (x : Vertex) : Along g x [] x
  | step {e es z} (mem : e ∈ g.EDGES) (more : Along g e.END es z) :
      Along g e.START (e :: es) z

def colours (es : List Deduction) : ColourPath := es.map Deduction.COLOUR

def Recorded (g : Graph) (x : Vertex) (es : List Deduction) : Prop :=
  ∃ z, Along g x es z ∧ Ancestral.path z x (colours es) ∈ g.PATHS

def Quiet (g : Graph) (x : Vertex) : Prop :=
  ∀ a ∈ g.PATHS, a.END ≠ x

def ZeroAt (d : Graph) (m : Deduction → Deduction) (x : Vertex) : Prop :=
  ∀ i ∈ d.EDGES, i.END = x → (m i).COLOUR = 0

structure Address (d g : Graph) where
  f : Vertex → Vertex
  m : Deduction → Deduction
  need : Vertex → List Deduction
  cover : EdgeMapProof.Cover d g f
  images : ∀ e ∈ d.EDGES, m e ∈ g.EDGES ∧ EdgeMapProof.Sends f e (m e)
  fixed : ∀ x ∈ d.NODES, (f x).COLLAPSED = false → f x = x
  active : ∀ x ∈ d.NODES, need x ≠ [] → (f x).COLLAPSED = true ∧ x.HYPOTHESIS = false
  link : ∀ e ∈ d.EDGES,
    need e.START = m e :: need e.END ∨
    (need e.START = [] ∧
      (((m e).COLOUR = 0 ∧ need e.END = [] ∧ ((f e.START).COLLAPSED = true ∨ Quiet g (f e.START))) ∨
       (Recorded g (f e.START) (m e :: need e.END) ∧ ZeroAt d m e.START)))

def Replay (t : ProofTree) (s : State) : Prop :=
  Reach t s ∧ Nonempty (Address (ndTreeToGraph t) s.graph)

namespace Address

variable {d g : Graph} (a : Address d g) {x : Vertex} {w : ColourPath} {u : Use Vertex}
  {r : Route} {tail : ColourPath}

def CanResume (x : Vertex) (word : ColourPath) : Prop :=
  word = colours (a.need x) ∨ (a.need x = [] ∧ ZeroAt d a.m x ∧
    ∃ s ∈ seedsAt g (a.f x), s.word = word)

theorem resume {b : Bool} (can : a.CanResume x w) (zero : ZeroAt d a.m x → b = true) :
    w ∈ continuations b (colours (a.need x)) (EdgeMapProof.restartSeeds g (a.f x)) := by
  rcases can with same|⟨empty,z,s,hs,rfl⟩
  · rw [same]; exact List.mem_cons_self
  · rw [zero z,empty]; exact EdgeMapProof.fresh hs

theorem leave (e : Deduction) (he : e ∈ d.EDGES) :
    ∃ word, a.CanResume e.START word ∧
      (word = (a.m e).COLOUR :: colours (a.need e.END) ∨
       (word = [] ∧ (a.m e).COLOUR = 0 ∧ a.need e.END = [])) := by
  rcases a.link e he with eq|⟨empty,⟨zero,n,_⟩|⟨⟨z,_,seed⟩,inputs⟩⟩
  · exact ⟨_,.inl rfl,.inl (by rw [eq]; rfl)⟩
  · exact ⟨[],.inl (by rw [empty]; rfl),.inr ⟨rfl,zero,n⟩⟩
  · refine ⟨colours (a.m e :: a.need e.END),.inr ⟨empty,inputs,
      .addressed z _,List.mem_eraseDups.mpr (Export.pool_mem _ _ _
        (List.contains_iff_mem.mpr seed)),rfl⟩,.inl rfl⟩

theorem use (mem : u.edge id x ∈ d.EDGES) (ok : cross u r = some tail) :
    ∃ i : Use Vertex, i.edge id (a.f x) ∈ g.EDGES ∧ i.port = a.f u.port ∧
    i.colour = (a.m (u.edge id x)).COLOUR ∧
    ∃ w, a.CanResume u.port w ∧ cross i (r.1,w) = some (colours (a.need x)) := by
  let e := u.edge id x
  obtain ⟨here,⟨start,finish⟩,label⟩ := a.images e mem
  change (a.m e).END = a.f x at finish
  obtain ⟨word,can,go⟩ := a.leave e mem
  refine ⟨portOf (a.m e),by rw [← finish]; exact here,start,rfl,word,can,?_⟩
  have prior : (u.label.isEmpty || depSetEq r.1 u.label) = true := by
    unfold cross at ok
    split at ok
    · assumption
    · contradiction
  have valid : ((portOf (a.m e)).label.isEmpty || depSetEq r.1 (portOf (a.m e)).label) = true := by
    change ((a.m e).DEPENDENCY.isEmpty || depSetEq r.1 (a.m e).DEPENDENCY) = true
    rcases label with l|l
    · simp [l]
    · rw [l]; exact prior
  change _ = _ :: colours (a.need x) ∨ (_ ∧ _ ∧ a.need x = []) at go
  rcases go with rfl|⟨rfl,hz,hn⟩
  · unfold cross; rw [if_pos valid]; simp [consume,portOf]
  · unfold cross; rw [if_pos valid]; simp [consume,portOf,hz,hn,colours]

end Address

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.HorizontalCompressionInput
open Flow Flow.Routes Flow.ProductionFlow Flow.ProductionRows

variable {d g : Graph} {t : ProofTree} {s : State}

theorem Address.lift (a : Address d g) (wf : WellFormed d) (formed : WellFormed g) (n : Nat) :
    ∀ x ∈ d.NODES, ∀ r ∈ ProductionRows.evaluate (productions d) d n x, ∀ w,
      a.CanResume x w → (r.1,w) ∈ finalRows g (a.f x) := by
  induction n with
  | zero => intro x _ r h; cases h
  | succ n ih =>
    intro x hx q hq w can
    have listed := a.cover.nodes _ hx
    have fixed : ProductionRows.step (productions g) g (finalRows g) (a.f x) = finalRows g (a.f x) :=
      kernel_standard_fixed (ProductionRows.kernel (productions g)) g formed _ listed
    rw [← fixed]
    apply (ProductionRows.mem_step_iff ..).mpr
    cases (ProductionRows.mem_step_iff (productions d) d (ProductionRows.evaluate (productions d) d n) x q).mp hq with
    | hyp sel member =>
      have hyp := EdgeMapProof.typing sel
      change x.HYPOTHESIS = true at hyp
      have seed : ∃ i ∈ seedsAt g (a.f x), i.word = w := by
        rcases can with eq|⟨_,_,hit⟩
        · have none : a.need x = [] := by
            by_contra h
            exact (Ne.symm Bool.false_ne_true) (hyp.symm.trans (a.active x hx h).2)
          exact ⟨.plain,EdgeMapProof.plain ..,by rw [eq,none]; rfl⟩
        · exact hit
      obtain ⟨i,hi,rfl⟩ := seed
      dsimp only
      rw [← a.cover.form x]
      exact .hyp (EdgeMapProof.selHyp listed (a.cover.hyp _ hyp)) hi
    | intro sel input go cont =>
      rename_i beta i ss r tail word
      have e := EdgeMapProof.incomingOf sel List.mem_cons_self
      obtain ⟨j,hj,sj,cj,v,hv,ok⟩ := a.use e go
      have form : (a.f x).FORMULA = beta >> j.port.FORMULA := by
        rw [sj,a.cover.form,a.cover.form]; exact beq_iff_eq.mp (EdgeMapProof.typing sel)
      have fed := ih i.port (domain_endpoints _ wf _ e).1 r input v hv
      rw [← sj] at fed
      exact .intro (r:=(r.1,v)) (EdgeMapProof.selIntro listed form hj) fed ok
        (a.resume can (fun zero => beq_iff_eq.mpr (cj.trans (zero _ e rfl))))
    | elim sel left right cm cn cont =>
      rename_i i j ss r z tail word
      have e := EdgeMapProof.incomingOf sel List.mem_cons_self
      have b := EdgeMapProof.incomingOf sel (List.mem_cons_of_mem _ List.mem_cons_self)
      obtain ⟨i',hi,si,ci,v,hv,ok⟩ := a.use e cm
      obtain ⟨j',hj,sj,cj,u,hu,ok'⟩ := a.use b cn
      have form : i'.port.FORMULA = j'.port.FORMULA >> (a.f x).FORMULA := by
        rw [si,sj,a.cover.form,a.cover.form,a.cover.form]; exact beq_iff_eq.mp (EdgeMapProof.typing sel)
      have one := ih i.port (domain_endpoints _ wf _ e).1 r left v hv
      have two := ih j.port (domain_endpoints _ wf _ b).1 z right u hu
      rw [← si] at one
      rw [← sj] at two
      exact .elim (rm:=(r.1,v)) (rn:=(z.1,u)) (EdgeMapProof.selElim listed form hi hj) one two ok ok'
        (a.resume can (fun zero => Bool.and_eq_true_iff.mpr
          ⟨beq_iff_eq.mpr (ci.trans (zero _ e rfl)),beq_iff_eq.mpr (cj.trans (zero _ b rfl))⟩))

def ReadsAt (g : Graph) (x : Vertex) (r : Route) : Prop :=
  ∃ key, ReadingTrees.vertex key = x ∧ Readings.Payload (productions g) g key r

theorem Address.reads (a : Address d g) (wf : WellFormed d) (formed : WellFormed g)
    {x : Vertex} (hx : x ∈ d.NODES) {r : Route} (hit : r ∈ finalRows d x) :
    ReadsAt g (a.f x) (r.1,colours (a.need x)) :=
  (Readings.occurrence_iff _ _ formed _ (a.cover.nodes x hx) _).mpr
    (a.lift wf formed _ x hx r hit _ (.inl rfl))

theorem Replay.live (src : GeneratedFamily t) (h : Replay t s) : Live t s := by
  obtain ⟨reach,⟨a⟩⟩ := h
  obtain ⟨wf,cl,ctx,b,eq,_⟩ := generated_tree_properties src
  have frame := frame_of_reach eq wf cl reach
  have formed := frame.formed wf cl
  have listed : top t ∈ (ndTreeToGraph t).NODES := encodeNDTreeAt_root_mem_nodes ..
  have same := frame.shape.2.1 _ (a.cover.nodes _ listed)
    ((a.cover.level _).trans (top_zero t))
  obtain ⟨r,hit⟩ := List.exists_mem_of_ne_nil _ (start_live src).2
  have reading := a.reads (Flow.tree_valid t wf cl).1 formed listed hit
  rw [same] at reading
  exact List.ne_nil_of_mem ((Readings.occurrence_iff _ _ formed _ frame.shape.1 _).mp reading)

end DLDS.NonHamiltonicity.RulesAlone
