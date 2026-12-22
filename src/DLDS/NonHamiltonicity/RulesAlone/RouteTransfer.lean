import DLDS.NonHamiltonicity.RulesAlone.SourceVertices

/-!
The names of the applicable rules classify their actions. When an action preserves edge
colors, transport of seeds and crossings preserves a nonempty row at the root.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.SharingFamily Compression.Ancestry
open Compression.Ancestry.Uniform Compression.Contraction
open Flow Flow.Semantic

variable {s : State} {u v : Vertex} {d : Graph} {p : Contraction.Plan} {t : ProofTree}
  {a : Adaptive.Action s} {k : Contraction.Kind}

def ruleNames : List String :=
  ["R0EE","R0IE","R0EI","R0II","R1XE","R1XI",
   "Re2EE","Rv2EE","Re2IE","Rv2IE","Re2EI","Rv2EI","Re2II","Rv2II",
   "Re3XE","Rv3XE","Re3XI","Rv3XI","joint-common-lambda","separate-use"]

theorem slot (matched : Contraction.plan d u v = .ok p) :
    if u.COLLAPSED then p.ruleType = 1 ∨ p.ruleType = 3 else p.ruleType = 0 ∨ p.ruleType = 2 := by
  have pair := Flow.Fusion.matched_pair d u v p matched
  have guard : (u != v && u.LEVEL == v.LEVEL && 0 < u.LEVEL && u.FORMULA == v.FORMULA) = true := by
    simpa only [Bool.and_eq_true,bne_iff_ne,beq_iff_eq,decide_eq_true_eq,and_assoc] using pair
  cases collapsed : u.COLLAPSED <;> cases rk : Contraction.freshKind d v <;>
    cases lk : Contraction.freshKind d u <;>
    simp only [Contraction.plan,guard,Bool.not_true,Bool.false_eq_true,
      if_false,if_true,Bool.not_false,collapsed,rk,lk,Bind.bind,Except.bind,Pure.pure,Except.pure] at matched
  all_goals repeat' first
    | contradiction
    | (replace matched := Flow.Fusion.skipGuard _ _ _ _ matched)
    | (replace matched := skipUnit _ _ _ matched)
    | (solve | injection matched with eq; subst p; dsimp; split <;> simp)
    | (split at matched <;> try simp_all only [Bool.false_eq_true,if_false,if_true])

theorem derived_kind (h : Contraction.freshKind d v = some k) (neg : v.HYPOTHESIS = false) :
    k = .introduction ∨ k = .elimination := by
  cases k with
  | hypothesis => exact (Bool.false_ne_true (neg.symm.trans (pure_empty (fresh_hyp_pure h)).1)).elim
  | extended => exact (fresh_not_extended _ _ h).elim
  | introduction => exact .inl rfl
  | elimination => exact .inr rfl

def Tagged (key name : String) : Prop := name = key ∨ name = key ++ "+ancestry-paths" ∨
  name = key ++ "+empty-label+ancestry-paths"

theorem slot_key (matched : Contraction.plan d u v = .ok p)
    (hu : u.HYPOTHESIS = false) (hv : v.HYPOTHESIS = false)
    :
    p.ruleName ∈ ruleNames := by
  have m := Flow.Fusion.matched_boundary _ _ _ _ matched
  have right := derived_kind m.rightKind hv
  have left := m.leftKind
  have typ := slot matched
  unfold Plan.ruleName
  cases flag : u.COLLAPSED
  · simp only [flag,Bool.false_eq_true,if_false] at left typ
    rcases derived_kind left hu with li|li <;> rcases right with ri|ri <;>
      rcases typ with n|n <;> rw [li,ri,n] <;> cases p.edgeCase <;> decide +kernel
  · simp only [flag,if_true] at left typ
    rcases right with ri|ri <;> rcases typ with n|n <;>
      rw [left,ri,n] <;> cases p.edgeCase <;> decide +kernel

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.SharingFamily Compression.Ancestry
open Flow Flow.Routes Flow.ProductionFlow Flow.ProductionRows

structure Transfer (g h : Graph) (f : Vertex → Vertex) : Prop extends EdgeMapProof.OnNodes g h f where
  edge : ∀ e ∈ g.EDGES, ∃ z ∈ h.EDGES, EdgeMapProof.Sends f e z ∧ z.COLOUR = e.COLOUR
  path : ∀ a ∈ g.PATHS, ∃ b ∈ h.PATHS, b.END = f a.END ∧ b.COLOURS = a.COLOURS

variable {g h : Graph} {f : Vertex → Vertex} {x : Vertex} {p : Production}
    {u : Use Vertex} {r : Route} {s : Seed Vertex} {w tail : ColourPath}

theorem Transfer.seed (m : Transfer g h f) (sel : ProductionRows.Selected (productions g) g x p)
    (mem : s ∈ p.seeds) : ∃ z ∈ seedsAt h (f x), z.word = s.word ∧ (z = .plain → s = .plain) := by
  cases s with
  | plain => exact ⟨.plain,EdgeMapProof.plain ..,rfl,fun _ => rfl⟩
  | addressed y w =>
    have old := List.all_eq_true.mp (Bool.and_eq_true_iff.mp sel.2).2 _ mem
    obtain ⟨b,hb,endAt,cols⟩ := m.path (Ancestral.path y x w) (List.contains_iff_mem.mp old)
    refine ⟨.addressed b.START b.COLOURS,List.mem_eraseDups.mpr
      (Export.pool_mem _ _ _ (List.contains_iff_mem.mpr ?_)),cols,by simp⟩
    change b.END = f x at endAt
    rw [← endAt]
    exact hb

theorem Transfer.resume (m : Transfer g h f) (sel : ProductionRows.Selected (productions g) g x p)
    {zero : Bool} (hw : w ∈ continuations zero tail p.seeds) :
    w ∈ continuations zero tail (EdgeMapProof.restartSeeds h (f x)) := by
  simp only [continuations,List.mem_cons] at hw ⊢
  rcases hw with done|next
  · exact .inl done
  split at next
  · rename_i can
    rw [if_pos can]
    obtain ⟨a,ha,rfl⟩ := List.mem_map.mp next
    obtain ⟨b,hb,eq,test⟩ := m.seed sel ha
    by_cases plain : b = .plain
    · left
      rw [test plain,List.isEmpty_iff.mp (Bool.and_eq_true_iff.mp can).2]; rfl
    · exact .inr (List.mem_map.mpr ⟨_,List.mem_filter.mpr ⟨hb,by simpa⟩,eq⟩)
  · contradiction

theorem Transfer.crossing (m : Transfer g h f) (he : u.edge id x ∈ g.EDGES)
    (go : cross u r = some tail) :
    ∃ i : Use Vertex, i.edge id (f x) ∈ h.EDGES ∧ i.port = f u.port ∧
      i.colour = u.colour ∧ cross i r = some tail := by
  obtain ⟨e,mem,⟨⟨src,tgt⟩,lab⟩,col⟩ := m.edge _ he
  change e.END = f x at tgt
  change e.COLOUR = u.colour at col
  change e.DEPENDENCY = [] ∨ e.DEPENDENCY = u.label at lab
  refine ⟨⟨e.START,e.COLOUR,e.DEPENDENCY⟩,by rw [← tgt];exact mem,src,col,?_⟩
  unfold cross at go ⊢
  split at go
  · rename_i ok
    rcases lab with l|l <;> simpa [l,col,ok,consume] using go
  · contradiction

abbrev finalRows (g : Graph) := ProductionRows.evaluate (productions g) g (stdFuel g)

theorem Transfer.lift (m : Transfer g h f) (wf : WellFormed g) (good : WellFormed h) (n : Nat) :
    ∀ x ∈ g.NODES, ProductionRows.evaluate (productions g) g n x ⊆ finalRows h (f x) := by
  induction n with
  | zero => intro x _ _ hit; cases hit
  | succ n ih =>
    intro x hx q hq
    have listed := m.nodes _ hx
    have insert : ProductionRows.step (productions h) h (finalRows h) (f x) = finalRows h (f x) :=
      (kernel_standard_fixed (ProductionRows.kernel (productions h)) h good _ listed)
    rw [← insert]
    apply (ProductionRows.mem_step_iff ..).mpr
    cases (ProductionRows.mem_step_iff (productions g) g (ProductionRows.evaluate (productions g) g n) x q).mp hq with
    | hyp sel member =>
      obtain ⟨z,hz,hw,_⟩ := m.seed sel member
      rw [← m.form x,← hw]
      exact .hyp (EdgeMapProof.selHyp listed (m.hyp _ (EdgeMapProof.typing sel))) hz
    | intro sel input go cont =>
      rename_i a i ss r tail word
      have e := EdgeMapProof.incomingOf sel List.mem_cons_self
      obtain ⟨j,hj,sj,cj,ok⟩ := m.crossing e go
      have form : (f x).FORMULA = a >> j.port.FORMULA := by
        rw [sj,m.form,m.form]; exact beq_iff_eq.mp (EdgeMapProof.typing sel)
      have fed := ih i.port (domain_endpoints _ wf _ e).1 input
      rw [← sj] at fed
      exact .intro (EdgeMapProof.selIntro listed form hj) fed ok (by rw [cj]; exact m.resume sel cont)
    | elim sel left right cm cn cont =>
      rename_i i j ss r z tail word
      have e := EdgeMapProof.incomingOf sel List.mem_cons_self
      have b := EdgeMapProof.incomingOf sel (List.mem_cons_of_mem _ List.mem_cons_self)
      obtain ⟨i',hi,si,ci,ok⟩ := m.crossing e cm
      obtain ⟨j',hj,sj,cj,ok'⟩ := m.crossing b cn
      have form : i'.port.FORMULA = j'.port.FORMULA >> (f x).FORMULA := by
        rw [si,sj,m.form,m.form,m.form]; exact beq_iff_eq.mp (EdgeMapProof.typing sel)
      have one := ih i.port (domain_endpoints _ wf _ e).1 left
      have two := ih j.port (domain_endpoints _ wf _ b).1 right
      rw [← si] at one
      rw [← sj] at two
      exact .elim (EdgeMapProof.selElim listed form hi hj) one two ok ok'
        (by rw [ci,cj]; exact m.resume sel cont)

variable {z : State} {a b : Vertex} {ph : Phase} {act : Adaptive.Action z} {t : ProofTree}

theorem transfer_live (src : GeneratedFamily t) (old : ReachableLive t z)
    (pair : (a,b) ∈ pending ph z.graph) (ok : rulesStep ph z a b = .ok act)
    {j : Vertex → Vertex} (m : Transfer z.graph act.next.graph j) : Live t act.next := by
  obtain ⟨wf,cl,ctx,body,eq,nonempty⟩ := generated_tree_properties src
  have f := frame_of_reach eq wf cl old.1
  have next := frame_of_reach eq wf cl (old.1.move pair ok)
  have matchRoot := next.shape.2.1 _ (m.nodes _ f.shape.1)
    ((m.level _).trans (top_zero t))
  obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ old.2
  have hit := m.lift (f.formed wf cl) (next.formed wf cl) _ _ f.shape.1 hr
  rw [matchRoot] at hit
  exact List.ne_nil_of_mem hit

theorem mde_transfer (pair : EdgeMapProof.Pair z.graph a b)
    (chosen : AncestrySchedule.action .mde z a b = some act) :
    Transfer z.graph act.next.graph (mdeLoc a b) := by
  obtain ⟨l,r,model⟩ := Existence.action_model _ _ _ _ chosen
  rw [model.1]
  exact ⟨(EdgeMapProof.mde_cover pair l r).toOnNodes,
    fun e he => ⟨_,(mde_mapping z a b l r).member e he,⟨⟨rfl,rfl⟩,.inr rfl⟩,rfl⟩,
    fun w hw => ⟨_,mde_retained_record z a b _ w hw,rfl,rfl⟩⟩

open Compression.LocalSelection
open private decreasingUse from DLDS.Compression.ContractionScan.Driver

theorem mde_live (src : GeneratedFamily t) (old : ReachableLive t z)
    (pair : (a,b) ∈ pending .mde z.graph) (ok : rulesStep .mde z a b = .ok act)
    (ordinary : act.name ≠ "separate-use") : Live t act.next := by
  obtain ⟨hu,_,ne,lev,form⟩ := pending_pair _ _ _ _ pair
  cases sched : AncestrySchedule.action .mde z a b with
  | some q =>
    have h : EmptyRoute.action .mde z a b = some q := by
      simp [EmptyRoute.action,GuardedContraction.action,sched]
    have eq : q = act := by simpa [rulesStep,h,Option.orElse,Option.elim] using ok
    subst q
    exact transfer_live src old pair ok (mde_transfer ⟨hu,ne,lev,form⟩ sched)
  | none =>
    have h : EmptyRoute.action .mde z a b = none := by
      simp [EmptyRoute.action,GuardedContraction.action,sched]
    cases hp : DistinctUses.plan z a b with
    | error msg => simp [rulesStep,h,hp,Option.orElse,Option.elim,Except.toOption] at ok
    | ok y =>
      simp only [rulesStep,h,hp,Option.orElse,Except.toOption,Option.bind_some,decreasingUse] at ok
      split at ok
      · cases ok; exact (ordinary rfl).elim
      · contradiction

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.SharingFamily Compression.Ancestry
open Compression.Ancestry.Uniform Compression.Contraction
open Flow Flow.Semantic

variable {s : State} {u v : Vertex} {d : Graph} {p : Contraction.Plan} {t : ProofTree}
  {ph : Phase} {a : Adaptive.Action s}

def TaggedAction (name : String) := ∃ key ∈ ruleNames, Tagged key name

theorem scheduled_tag (hu : u.HYPOTHESIS = false) (hv : v.HYPOTHESIS = false)
    (h : AncestrySchedule.action .mue s u v = some a) : TaggedAction a.name := by
  unfold AncestrySchedule.action at h
  cases q : AncestrySchedule.next .mue s u v with
  | none => simp [q] at h
  | some out =>
    obtain ⟨name,z⟩ := out
    simp only [q,Bind.bind,Option.bind] at h
    split at h
    · cases h
      change TaggedAction name
      simp only [AncestrySchedule.next] at q
      split at q
      · rename_i p matched
        split at q
        · cases q; exact ⟨_,slot_key matched hu hv,.inr (.inl rfl)⟩
        · contradiction
      · cases j : joint s u v with
        | none => simp [j] at q
        | some y =>
          simp only [j,Option.map_some,Option.some.injEq,Prod.mk.injEq] at q
          exact ⟨"joint-common-lambda",by decide,.inl q.1.symm⟩
    · contradiction

theorem original_tag (hu : u.HYPOTHESIS = false) (hv : v.HYPOTHESIS = false)
    (h : EmptyRoute.action .mue s u v = some a) : TaggedAction a.name := by
  cases g : GuardedContraction.action .mue s u v with
  | some z =>
    simp only [EmptyRoute.action,g] at h
    cases h
    cases hp : Contraction.plan s.graph u v with
    | error m =>
      simp only [GuardedContraction.action,hp] at g
      exact scheduled_tag hu hv g
    | ok p =>
      simp only [GuardedContraction.action,hp] at g
      split at g
      · exact scheduled_tag hu hv g
      · split at g
        · cases g; exact ⟨_,slot_key hp hu hv,.inr (.inl rfl)⟩
        · contradiction
  | none =>
    cases hp : EmptyRoute.plan s.graph u v with
    | error m => simp [EmptyRoute.action,g,hp] at h
    | ok p =>
      simp only [EmptyRoute.action,g,hp] at h
      split at h
      · cases h
        cases hm : Contraction.plan (EmptyRoute.mark s.graph) u v with
        | error m => simp [EmptyRoute.plan,hm,Except.map] at hp
        | ok q =>
          simp only [EmptyRoute.plan,hm,Except.map,Except.ok.injEq] at hp
          subst p
          exact ⟨_,slot_key hm hu hv,.inr (.inr rfl)⟩
      · contradiction

open Compression.LocalSelection
open private decreasingUse from DLDS.Compression.ContractionScan.Driver

theorem fallback_name (h : rulesStep ph s u v = .ok a)
    (none : EmptyRoute.action ph s u v = Option.none) : a.name = "separate-use" := by
  cases hp : DistinctUses.plan s u v with
  | error msg => simp [rulesStep,none,hp,Option.orElse,Option.elim,Except.toOption] at h
  | ok y =>
    simp only [rulesStep,none,hp,Option.orElse,Except.toOption,Option.bind_some,decreasingUse] at h
    split at h
    · cases h; rfl
    · contradiction

theorem alternatives (src : GeneratedFamily t) (prior : ReachableLive t s)
    (mem : (u,v) ∈ pending ph s.graph) (act : rulesStep ph s u v = .ok a) :
    Live t a.next ∨ (TaggedAction a.name ∧ u.HYPOTHESIS = false ∧ v.HYPOTHESIS = false) := by
  cases ph with
  | mue =>
    obtain ⟨hu,hv⟩ := no_mue_hypothesis src prior.1 mem
    refine .inr ⟨?_,hu,hv⟩
    cases alt : EmptyRoute.action .mue s u v with
    | some z =>
      have eq : z = a := by simpa [rulesStep,alt,Option.orElse,Option.elim] using act
      subst z
      exact original_tag hu hv alt
    | none => exact ⟨"separate-use",by decide,.inl (fallback_name act alt)⟩
  | mde =>
    obtain ⟨hu,hv,ne,lev,form⟩ := pending_pair _ _ _ _ mem
    cases sched : AncestrySchedule.action .mde s u v with
    | some z =>
      have yes : EmptyRoute.action .mde s u v = some z := by
        simp [EmptyRoute.action,GuardedContraction.action,sched]
      have eq : z = a := by simpa [rulesStep,yes,Option.orElse,Option.elim] using act
      subst z
      exact .inl (transfer_live src prior mem act (mde_transfer ⟨hu,ne,lev,form⟩ sched))
    | none =>
      have no : EmptyRoute.action .mde s u v = none := by
        simp [EmptyRoute.action,GuardedContraction.action,sched]
      have planResult := (rules_origin act).resolve_left (by simp [no])
      have sep := family_separated src prior.1
      have imp (left : u.HYPOTHESIS = true) : False := by
        obtain ⟨wf,cl,ctx,b,eq,_⟩ := generated_tree_properties src
        have f := frame_of_reach eq wf cl prior.1
        obtain ⟨right,empty⟩ := sep _ hu left _ hv lev form
        obtain ⟨y,yes⟩ := pure_priority (family_sources src prior.1) (f.formed wf cl) f.walks mem
          (pure_of_empty left (sep _ hu left _ hu rfl rfl).2) (pure_of_empty right empty) planResult
        rw [sched] at yes; contradiction
      exact .inr ⟨⟨"separate-use",by decide,.inl (fallback_name act no)⟩,
        Bool.eq_false_iff.mpr imp,
        Bool.eq_false_iff.mpr (fun right => imp (sep _ hv right _ hu lev.symm form.symm).1)⟩

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.SharingFamily

def expansions (key : String) : List String :=
  [key,key ++ "+ancestry-paths",key ++ "+empty-label+ancestry-paths"]

theorem includes_tag {k n : String} (h : Tagged k n) : n ∈ expansions k := by
  simpa [expansions,Tagged] using h

end DLDS.NonHamiltonicity.RulesAlone
