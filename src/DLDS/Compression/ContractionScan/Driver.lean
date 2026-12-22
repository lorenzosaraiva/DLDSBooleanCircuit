import DLDS.Compression.OrdinaryContraction

 

namespace DLDS.Compression.ContractionScan
open Fusion SharingFamily DLDS.Flow HorizontalCompressionInput

abbrev Step := (s : State) → Vertex → Vertex → Except (Reason × String) (Adaptive.Action s)

def fallback (goal : Formula) (s : State) (u v : Vertex) (earlier : Reason × String) :
    Except (Reason × String) (Adaptive.Action s) := do
  let next ← (DistinctUses.plan s u v).mapError (fun _ => earlier)
  if h : next.graph.NODES.length < s.graph.NODES.length then
    Admission.checkAction goal ⟨u,v,"separate-use",next,h⟩
  else .error (.noRule,"separate-use requires fewer vertices")

/-- The ordinary graph check takes priority over the separately coloured use. -/
def trial (goal : Formula) (phase : Phase) : Step := fun s u v =>
  (Admission.trial goal phase s u v).tryCatch (fallback goal s u v)

/-- The scheduler accepts any decreasing trial. -/
def runWith (step : Phase → Step) (s : State) : Result :=
  let stage := fun p (z : State) => DistinctUses.scanWith p (step p) z [] (pending p z.graph)
  Admission.runPhases (stage .mue) (stage .mde) s

end DLDS.Compression.ContractionScan

namespace DLDS.Compression.LocalSelection
open Fusion SharingFamily HorizontalCompressionInput

private def decreasingUse (s : State) (u v : Vertex) (next : State) : Option (Adaptive.Action s) :=
  if h : next.graph.NODES.length < s.graph.NODES.length then some ⟨u,v,"separate-use",next,h⟩ else none
end DLDS.Compression.LocalSelection

namespace DLDS.Compression
open Fusion SharingFamily HorizontalCompressionInput
open LocalSelection
def rulesStep (phase : Phase) : ContractionScan.Step := fun s u v =>
  ((EmptyRoute.action phase s u v).orElse fun _ =>
    (DistinctUses.plan s u v).toOption.bind (LocalSelection.decreasingUse s u v)).elim
      (.error (.noRule,"no decreasing rule")) Except.ok

def rulesGraph (step : Phase → ContractionScan.Step) (t : DLDS.NaturalDeduction.Tree) : Graph :=
  (Output.exportState (ContractionScan.runWith step (initial t)).state).graph
/-- Applies the rules of horizontal compression to the encoded tree, pair by pair. -/
def compressRules := rulesGraph rulesStep


theorem rules_origin {ph s u v} {a : Adaptive.Action s} (h : rulesStep ph s u v=.ok a) :
    EmptyRoute.action ph s u v=some a ∨ DistinctUses.plan s u v=.ok a.next := by
  cases ordinary : EmptyRoute.action ph s u v with
  | some b =>
    left
    simpa [rulesStep,ordinary,Option.orElse,Option.elim] using h
  | none =>
    right
    cases sel : DistinctUses.plan s u v with
    | error => simp [rulesStep,ordinary,sel,Option.orElse,Except.toOption,Option.elim] at h
    | ok z =>
      simp only [rulesStep,ordinary,Option.orElse,sel,Except.toOption,Option.bind_some,LocalSelection.decreasingUse] at h
      split at h <;> simp_all [Option.elim]
      exact congrArg Adaptive.Action.next h

end DLDS.Compression

namespace DLDS.Compression.ContractionScan
open Fusion SharingFamily DLDS.Flow HorizontalCompressionInput

def runTree (t : DLDS.NaturalDeduction.Tree) := runWith (trial t.conclusion) (initial t)
/-- Applies the rules pair by pair and keeps a merge only when Flow accepts the graph after it. -/
def _root_.DLDS.Compression.compressPairwise (t : DLDS.NaturalDeduction.Tree) : Graph :=
  (Output.exportState (runTree t).state).graph

def _root_.DLDS.Compression.compressPairwiseGraph (goal : Formula) (g : Graph) : Graph :=
  (runWith (trial goal) ⟨g,[]⟩).state.graph

end DLDS.Compression.ContractionScan

namespace DLDS.Compression
open Fusion SharingFamily DLDS.Flow HorizontalCompressionInput

/-- Flow accepts the graph and the conclusion of the tree is at a root. -/
def accepted (t : DLDS.NaturalDeduction.Tree) (g : Graph) : Bool :=
  validB g && DLDS.hasGoal t.conclusion g

/-- Applies the rules of horizontal compression and evaluates Flow on the result. If Flow accepts it, with the conclusion at a root, that graph is the compressed proof. Otherwise the two phases are repeated and a merge is kept only when Flow accepts the graph after it. -/
def compress (t : DLDS.NaturalDeduction.Tree) : Graph :=
  let g := compressRules t
  if accepted t g then g else compressPairwise t

def compressGraph (goal : Formula) (g : Graph) : Graph :=
  let d := (ContractionScan.runWith rulesStep ⟨g,[]⟩).state.graph
  if validB d && DLDS.hasGoal goal d then d else compressPairwiseGraph goal g

theorem compress_eq_compressRules_of_accepted (t : DLDS.NaturalDeduction.Tree)
    (h : accepted t (compressRules t) = true) : compress t = compressRules t := by
  simp only [compress,h,ite_true]

theorem compress_eq_compressPairwise_of_not_accepted (t : DLDS.NaturalDeduction.Tree)
    (h : ¬ accepted t (compressRules t) = true) : compress t = compressPairwise t := by
  simp only [compress,if_neg h]

end DLDS.Compression

namespace DLDS.Compression.ContractionScan
open Fusion SharingFamily DLDS.Flow HorizontalCompressionInput

/-- Select the step function of the scan that supplies the published graph. -/
def selectedStep (t : DLDS.NaturalDeduction.Tree) : Phase → Step :=
  if accepted t (compressRules t) then rulesStep else trial t.conclusion

theorem compress_as_run (t : DLDS.NaturalDeduction.Tree) :
    compress t = (runWith (selectedStep t) (initial t)).state.graph := by
  by_cases h : accepted t (compressRules t) = true
  · simp only [compress,selectedStep,h,ite_true]; rfl
  · simp only [compress,selectedStep,if_neg h]; rfl

private theorem check_fields {s : State} {g : Formula} {a z : Adaptive.Action s}
    (h : Admission.checkAction g a = .ok z) :
    a=z ∧ validB z.next.graph=true ∧ goalCheck g z.next=true := by
  unfold Admission.checkAction at h
  split at h <;> try contradiction
  split at h <;> try contradiction
  cases h
  exact ⟨rfl,by assumption,by assumption⟩

/-- Each accepted step records its writer, its valid graph and its matching root. -/
theorem trial_origin {goal phase s u v} {a : Adaptive.Action s} (h : trial goal phase s u v=.ok a) :
    (EmptyRoute.action phase s u v=some a ∨ DistinctUses.plan s u v=.ok a.next) ∧
      validB a.next.graph=true ∧ goalCheck goal a.next=true := by
  cases prior : Admission.trial goal phase s u v with
  | ok x =>
    have eq : x=a := by simpa [trial,prior,Except.tryCatch] using h
    subst x
    have checks := Admission.trial_checks _ _ _ _ _ _ prior
    refine ⟨Or.inl ?_,checks⟩
    cases act : EmptyRoute.action phase s u v with
    | none => simp [Admission.trial,act] at prior
    | some z =>
      have p : Admission.checkAction goal z=.ok a := by simpa [Admission.trial,act] using prior
      rw [(check_fields p).1]
  | error e =>
    have hh : fallback goal s u v e=.ok a := by simpa [trial,prior,Except.tryCatch] using h
    cases plan : DistinctUses.plan s u v with
    | error _ => simp [fallback,plan,Except.mapError,Bind.bind,Except.bind] at hh
    | ok z =>
      simp only [fallback,plan,Except.mapError,Bind.bind,Except.bind] at hh
      split at hh <;> try contradiction
      obtain ⟨eq,pass⟩ := check_fields hh
      refine ⟨Or.inr ?_,pass⟩
      exact congrArg Except.ok (congrArg Adaptive.Action.next eq)

theorem selected_origin {t phase s u v} {a : Adaptive.Action s}
    (h : selectedStep t phase s u v = .ok a) :
    EmptyRoute.action phase s u v = some a ∨ DistinctUses.plan s u v = .ok a.next := by
  unfold selectedStep at h
  split at h
  · exact rules_origin h
  · exact (trial_origin h).1

/-- State predicates preserved by every accepted pending pair hold after either phase. -/
theorem scan_admissible (P : State → Prop) (phase : Phase) (step : Step)
    (allowed : State → Vertex × Vertex → Prop)
    (pendingAllowed : ∀ z x, x∈pending phase z.graph → allowed z x)
    (keep : ∀ s u v (a : Adaptive.Action s), allowed s (u,v) →
      step s u v = .ok a → P s → P a.next)
    (s : State) (skip : List Skip) (todo : List (Vertex × Vertex)) (sub : ∀ x∈todo, allowed s x)
    (start : P s) : P (DistinctUses.scanWith phase step s skip todo).state := by
  fun_induction DistinctUses.scanWith phase step s skip todo with
  | case1 => exact start
  | case2 _ _ _ _ _ seen ih => simpa only [if_pos seen] using ih (fun _ hm => sub _ (List.mem_cons_of_mem _ hm)) start
  | case3 _ _ _ _ _ unseen _ _ chosen ih =>
    simpa only [if_neg unseen,chosen] using ih (fun _ hm => sub _ (List.mem_cons_of_mem _ hm)) start
  | case4 s _ u v _ unseen a chosen _ ih =>
    simpa only [if_neg unseen,chosen] using ih (pendingAllowed _) (keep s u v a (sub _ List.mem_cons_self) chosen start)

/-- State predicates preserved by every accepted pending pair hold after either phase. -/
theorem scan_invariant (P : State → Prop) (phase : Phase) (step : Step)
    (keep : ∀ s u v (a : Adaptive.Action s), (u,v) ∈ pending phase s.graph →
      step s u v = .ok a → P s → P a.next)
    (s : State) (skip : List Skip) (todo : List (Vertex × Vertex)) (sub : todo ⊆ pending phase s.graph)
    (start : P s) : P (DistinctUses.scanWith phase step s skip todo).state :=
  scan_admissible P phase step (fun z x => x∈pending phase z.graph) (fun _ _ h => h) keep s skip todo sub start

theorem run_invariant (P : State → Prop) (step : Phase → Step) (z : State) (start : P z)
    (keep : ∀ phase s u v (a : Adaptive.Action s), (u,v)∈pending phase s.graph →
      step phase s u v=.ok a → P s → P a.next) : P (runWith step z).state :=
  scan_invariant P .mde _ (keep _) _ [] _ (fun _ h => h)
    (scan_invariant P .mue _ (keep _) z [] _ (fun _ h => h) start)

theorem _root_.DLDS.Compression.compressPairwise_valid (t : DLDS.NaturalDeduction.Tree)
    (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    Valid (compressPairwise t) ∧ ∃ v, RootAt (compressPairwise t) v ∧ v.FORMULA=t.conclusion := by
  let P := fun s : State => validB s.graph=true ∧ goalCheck t.conclusion s=true
  have start : P (initial t) := ⟨(validB_iff _).mpr (tree_valid t wf closed),initial_goal t⟩
  obtain ⟨valid,root⟩ := run_invariant P (trial t.conclusion) _ start (fun _ _ _ _ _ _ h _ => (trial_origin h).2)
  obtain ⟨v,mem,term,eq⟩ := (Goal.hasRoot_iff ..).mp root
  exact ⟨(validB_iff _).mp valid,v,⟨mem,List.isEmpty_iff.mp term⟩,eq⟩

theorem _root_.DLDS.Compression.compressPairwise_nodes_le (t : DLDS.NaturalDeduction.Tree) :
    (compressPairwise t).NODES.length ≤ (ndTreeToGraph t).NODES.length :=
  run_invariant (fun s => s.graph.NODES.length ≤ (ndTreeToGraph t).NODES.length)
    (trial t.conclusion) (initial t) (Nat.le_refl _)
    (fun _ _ _ _ a _ _ h => a.decreases.le.trans h)

theorem _root_.DLDS.Compression.compress_valid (t : DLDS.NaturalDeduction.Tree)
    (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    Valid (compress t) ∧ ∃ v, RootAt (compress t) v ∧ v.FORMULA=t.conclusion := by
  by_cases pass : accepted t (compressRules t) = true
  · rw [compress_eq_compressRules_of_accepted t pass]
    obtain ⟨valid,goal⟩ := Bool.and_eq_true_iff.mp pass
    obtain ⟨v,mem,terminal,eq⟩ := (Goal.hasRoot_iff ..).mp goal
    exact ⟨(validB_iff _).mp valid,v,⟨mem,List.isEmpty_iff.mp terminal⟩,eq⟩
  · rw [compress_eq_compressPairwise_of_not_accepted t pass]
    exact compressPairwise_valid t wf closed

theorem _root_.DLDS.Compression.compress_nodes_le (t : DLDS.NaturalDeduction.Tree) :
    (compress t).NODES.length ≤ (ndTreeToGraph t).NODES.length := by
  by_cases rulesAccepted : accepted t (compressRules t) = true
  · rw [compress_eq_compressRules_of_accepted t rulesAccepted]
    exact run_invariant (fun s => s.graph.NODES.length ≤ (ndTreeToGraph t).NODES.length)
      rulesStep (initial t) (Nat.le_refl _) (fun _ _ _ _ a _ _ h => a.decreases.le.trans h)
  · rw [compress_eq_compressPairwise_of_not_accepted t rulesAccepted]
    exact compressPairwise_nodes_le t

end DLDS.Compression.ContractionScan

namespace DLDS.Compression
open DLDS.Flow DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness HorizontalCompressionInput
theorem derivable_iff_valid (goal : Formula) :
    DLDS.NaturalDeduction.Derives [] goal ↔
      ∃ g v, Valid g ∧ RootAt g v ∧ v.FORMULA = goal := by
  constructor
  · intro h
    obtain ⟨t,wf,closed,rfl⟩ := (derivable_iff_valid_root goal).mp h
    obtain ⟨valid,v,root,eq⟩ := compress_valid t wf closed
    exact ⟨_,v,valid,root,eq⟩
  · rintro ⟨g,v,h,root,rfl⟩
    exact (DLDS.Flow.main g ⟨g,[]⟩).2.2.2.1 h v root.1 (List.isEmpty_iff.mpr root.2)

end DLDS.Compression
