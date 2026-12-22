import DLDS.NonHamiltonicity.RulesAlone.RulePreservation

/-!
The first phase leaves no pending pair with a core formula. This persists through the second
phase and ensures that the root row remains nonempty when the scan finishes.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction NonHamiltonicity.GraphProof
open Flow Flow.Semantic Flow.Routes

def NoPendingCore (n : Nat) (g : Graph) : Prop :=
  ∀ p ∈ pending .mue g, ¬Core n p.1.FORMULA

def SecondPhaseInvariant (t : ProofTree) (n : Nat) (s : State) : Prop :=
  ReachableLive t s ∧ NoPendingCore n s.graph

variable {t : ProofTree} {n k : Nat} {s : State} {u v : Vertex}

theorem first_phase_invariant (keep : ∀ key ∈ ruleNames, PreservesInvariant key) (sc : Scheme t n k)
    (index : Indexed n k (ndTreeToGraph t))
    (s : State) (skip : List Skip) (todo : List (Vertex × Vertex))
    (q : Queue s.graph skip todo) (before : Ahead s.graph skip)
    (tail : Remaining n s.graph todo) (ignored : Ignored n s.graph skip) (start : ScanInvariant t n k s) :
    SecondPhaseInvariant t n (DistinctUses.scanWith .mue (rulesStep .mue) s skip todo).state := by
  fun_induction DistinctUses.scanWith .mue (rulesStep .mue) s skip todo with
  | case1 =>
    obtain ⟨pre,eq,bad⟩ := tail
    rw [List.append_nil] at eq
    exact ⟨⟨start.past,start.replay.live sc.1⟩,fun _ h => bad _ (eq ▸ h)⟩
  | case2 s skip u v rest seen ih =>
    have mem : (u,v) ∈ pending .mue s.graph := q.sub List.mem_cons_self
    have small : ¬Core n u.FORMULA := fun keyU =>
      ignored _ (pending_pair _ _ _ _ mem).1 keyU _ seen
    exact ih (q.shrink (fun _ h => h) seen) before (tail.shrink small) ignored start
  | case3 s skip u v rest unseen reason message chosen ih =>
    have mem : (u,v) ∈ pending .mue s.graph := q.sub List.mem_cons_self
    have hu := (pending_pair _ _ _ _ mem).1
    have small : ¬Core n u.FORMULA := by
      intro keyU
      have first := tail.first (List.Nodup.of_map Vertex.NUMBER start.ports.numbers)
        (no_mue_hypothesis sc.1 start.past mem).1 keyU
      obtain ⟨a,act⟩ := start.success sc mem (before _ mem unseen) first keyU
      rw [act] at chosen;contradiction
    let e : Skip := ⟨.mue,u.NUMBER,v.NUMBER,reason,message⟩
    have more := more_skip skip e
    have marked : skippedB (e::skip) (key (u,v)) = true := by simp [skippedB,e,key]
    have next : Ahead s.graph (e::skip) := fun p hp fresh =>
      before _ hp (fun h => fresh (more _ h))
    have moreOmit : Ignored n s.graph (e::skip) := by
      intro x hx keyX y hit
      have ne : x.NUMBER ≠ u.NUMBER := fun same => small (by
        rw [←List.inj_on_of_nodup_map start.ports.numbers hx hu same];exact keyX)
      apply ignored _ hx keyX y
      simpa [skippedB,e,ne] using hit
    exact ih (q.shrink more marked) next (tail.shrink small) moreOmit start
  | case4 s skip u v rest unseen a chosen _ ih =>
    have mem : (u,v) ∈ pending .mue s.graph := q.sub List.mem_cons_self
    obtain ⟨hu,_,ne,level,form⟩ := pending_pair _ _ _ _ mem
    have pair : EdgeMapProof.Pair s.graph u v := ⟨hu,ne,level,form⟩
    have m := dispatch_map pair (dispatch sc.1 start.past mem chosen)
    have order := Ahead.next (a:=a) q before unseen m
    have first := tail.first (List.Nodup.of_map Vertex.NUMBER start.ports.numbers)
      (no_mue_hypothesis sc.1 start.past mem).1
    obtain ⟨name,tag,hit⟩ := tag_mue sc.1 start.past mem chosen
    have now := keep _ tag t n k sc index s u v a mem chosen hit (before _ mem unseen)
      tail.low first start
    exact ih (queue_all _ _) order ⟨[],rfl,by simp⟩ (ignored.move m pair) now.1

theorem first_phase_complete (keep : ∀ key ∈ ruleNames, PreservesInvariant key) (src : GeneratedFamily t) :
    ∃ n k, Scheme t n k ∧ SecondPhaseInvariant t n (firstStage t).state := by
  obtain ⟨n,k,sc,index,labels⟩ := source_index src
  exact ⟨n,k,sc,first_phase_invariant keep sc index _ [] _ (queue_all _ _)
    (fun _ _ _ => initial_above t _) ⟨[],rfl,by simp⟩
    (fun _ _ _ _ => by simp [skippedB]) (ScanInvariant.start src labels n)⟩

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction NonHamiltonicity.GraphProof
open Flow Flow.Semantic Flow.Routes

variable {t : ProofTree} {s : State} {n k : Nat} {u v : Vertex} {a : Adaptive.Action s} {ph : Phase}

theorem NoPendingCore.move (src : GeneratedFamily t) (past : Reach t s)
    (mem : (u,v) ∈ pending ph s.graph) (act : rulesStep ph s u v = .ok a)
    (before : NoPendingCore n s.graph) : NoPendingCore n a.next.graph := by
  obtain ⟨hu,_,ne,lev,form⟩ := pending_pair _ _ _ _ mem
  obtain ⟨f,c⟩ := EdgeMapProof.image ⟨hu,ne,lev,form⟩ act
  have now := past.move mem act
  have pull (w : Vertex) (hw : w ∈ a.next.graph.NODES) (der : w.HYPOTHESIS = false) :
      ∃ r ∈ s.graph.NODES, f r = w ∧ r.HYPOTHESIS = false := by
    obtain ⟨e,he,atW⟩ := ((family_sources src now).covered _ hw).resolve_left (by simp [der])
    obtain ⟨i,hi,_,finish⟩ := c.back _ he
    exact ⟨_,(domain_endpoints _ (formed_replay src past) _ hi).2,
      finish.symm.trans atW,FeedTarget src past hi⟩
  rintro ⟨x,y⟩ hp keyX
  obtain ⟨hx,hy,diff,level,same⟩ := pending_pair _ _ _ _ hp
  obtain ⟨dx,dy⟩ := no_mue_hypothesis src now hp
  obtain ⟨i,hi,rfl,flag⟩ := pull x hx dx
  obtain ⟨j,hj,rfl,_⟩ := pull y hy dy
  rw [c.level,c.level] at level
  rw [c.form,c.form] at same
  change Core n (f i).FORMULA at keyX
  rw [c.form] at keyX
  rcases peer_pending hi flag hj (fun eq => diff (congrArg f eq)) level same with hit|hit
  · exact before _ hit keyX
  · exact before _ hit (by change Core n j.FORMULA;rwa [←same])

theorem SecondPhaseInvariant.move (sc : Scheme t n k) (old : SecondPhaseInvariant t n s)
    (mem : (u,v) ∈ pending .mde s.graph) (act : rulesStep .mde s u v = .ok a) :
    SecondPhaseInvariant t n a.next := by
  refine ⟨⟨old.1.1.move mem act,?_⟩,old.2.move sc.1 old.1.1 mem act⟩
  by_cases ordinary : a.name ≠ "separate-use"
  · exact mde_live sc.1 old.1 mem act ordinary
  rcases alternatives sc.1 old.1 mem act with live|⟨_,der,_⟩
  · exact live
  have mue : (u,v) ∈ pending .mue s.graph :=
    List.mem_mergeSort.mpr (List.mem_filter.mpr
      ⟨(List.mem_filter.mp (List.mem_mergeSort.mp mem)).1,by simp [pureHyp,der]⟩)
  have low : LowEnough n s.graph u := fun p hp core => (old.2 p hp core).elim
  have common := low.align sc old.1.1 mue (fun eq => old.2 _ mue (.inl eq))
  cases sched : AncestrySchedule.action .mde s u v with
  | none =>
    have no : EmptyRoute.action .mde s u v = none := by
      simp [EmptyRoute.action,GuardedContraction.action,sched]
    exact (separate_unaligned ((rules_origin act).resolve_left (by simp [no])) common).elim
  | some z =>
    obtain ⟨hu,_,ne,lev,form⟩ := pending_pair _ _ _ _ mem
    have yes : EmptyRoute.action .mde s u v = some z := by
      simp [EmptyRoute.action,GuardedContraction.action,sched]
    have eq : z = a := by simpa [rulesStep,yes,Option.orElse,Option.elim] using act
    subst z
    exact transfer_live sc.1 old.1 mem act (mde_transfer ⟨hu,ne,lev,form⟩ sched)

theorem second_phase_preserves (sc : Scheme t n k) (start : SecondPhaseInvariant t n s) :
    SecondPhaseInvariant t n (DistinctUses.scanWith .mde (rulesStep .mde) s [] (pending .mde s.graph)).state :=
  ContractionScan.scan_invariant (SecondPhaseInvariant t n) .mde _ (fun _ _ _ _ hp ha old => old.move sc hp ha) _ _ _
    (fun _ h => h) start

theorem generated_family_accepted (keep : ∀ key ∈ ruleNames, PreservesInvariant key) (src : GeneratedFamily t) :
    accepted t (compressRules t) = true := by
  obtain ⟨n,k,sc,start⟩ := first_phase_complete keep src
  exact (accepted_iff_final_row src).mpr (second_phase_preserves sc start).1.2

end DLDS.NonHamiltonicity.RulesAlone
