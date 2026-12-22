import DLDS.Search.ReadingTests


namespace DLDS.Search.ReadingSelectors

open DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
open DLDS.Flow.ProductionReadings DLDS.Flow.ReadingTrees DLDS.Flow.Semantic
open DLDS.Search.ReadingTests DLDS.Search.LocalTests

/-- A finite reading instruction selects a table entry and a word at each occurrence. -/
inductive Selector where
  /-- Select a hypothesis seed. -/
  | hyp (entry word : Nat)
  /-- Select an introduction and its premise. -/
  | intro (entry word : Nat) (premise : Selector)
  /-- Select an elimination with its major and minor premises in that order. -/
  | elim (entry word : Nat) (major minor : Selector)

/-- Number of occurrences along a longest branch, counting the leaf. -/
def Selector.height : Selector → Nat
  | .hyp .. => 1
  | .intro _ _ p => p.height + 1
  | .elim _ _ p q => max p.height q.height + 1


/-- Test that every entry index and every word index lies below the same bound. -/
def Selector.IndicesBelow (s : Selector) (B : Nat) : Prop :=
  match s with
  | .hyp i j => i < B ∧ j < B
  | .intro i j p => i < B ∧ j < B ∧ p.IndicesBelow B
  | .elim i j p q => i < B ∧ j < B ∧ p.IndicesBelow B ∧ q.IndicesBelow B

/-- The larger of the table length and one more than its largest seed count. -/
def indexBound (productionList : _root_.DLDS.Flow.ProductionList) : Nat :=
  max productionList.length ((productionList.map fun e => e.2.seeds.length).foldr max 0 + 1)

/-- Read the selected entry and check its authorization in the graph. -/
def entryAt (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (i : Nat) : Option (Vertex × Production) := do
  let (v, p) ← productionList[i]?
  if authorizedB d v p then some (v,p) else none

/-- Successful entry lookup records the exact slot and its authorization. -/
theorem entryAt_eq {productionList d i v p} :
    entryAt productionList d i = some (v,p) ↔ productionList[i]? = some (v,p) ∧ authorizedB d v p = true := by
  cases e : productionList[i]? with
  | none => simp [entryAt,e]
  | some value =>
    rcases value with ⟨x,y⟩
    cases h : authorizedB d x y <;> simp [entryAt,e,h] <;> grind

/-- Evaluate the choices at their own occurrences, checking both ports and crossing tails. -/
def run (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) : Selector → Option (Vertex × Route)
  | .hyp i j =>
    match entryAt productionList d i with
    | some (v,.hyp seeds) => seeds[j]?.map fun s => (v,DLDS.Flow.normalizeDep [v.FORMULA],s.word)
    | _ => none
  | .intro i j p =>
    match entryAt productionList d i, run productionList d p with
    | some (v,.intro a u seeds), some (x,r) =>
      if x = u.port then do
        let t ← cross u r
        let w ← (continuations (u.colour == 0) t seeds)[j]?
        return (v,depRemove r.1 a,w)
      else none
    | _, _ => none
  | .elim i j p q =>
    match entryAt productionList d i, run productionList d p, run productionList d q with
    | some (v,.elim u z seeds), some (x,r), some (y,b) =>
      if x = u.port ∧ y = z.port then do
        let t ← cross u r
        let f ← cross z b
        if t = f then do
          let w ← (continuations (u.colour == 0 && z.colour == 0) t seeds)[j]?
          return (v,mergeDependencies b.1 r.1,w)
        else none
      else none
    | _, _, _ => none

/-- A successful entry lookup selects an authorized production of the table. -/
theorem selected_of_entry {productionList d i v p} (h : entryAt productionList d i = some (v,p)) :
    Selected productionList d v p :=
  ⟨List.mem_iff_getElem?.mpr ⟨i,(entryAt_eq.mp h).1⟩,(entryAt_eq.mp h).2⟩

/-- Each selected production has a table index at which authorized lookup succeeds. -/
theorem entry_of_selected {productionList d v p} (h : Selected productionList d v p) :
    ∃ i, entryAt productionList d i = some (v,p) := by
  obtain ⟨i,hi⟩ := List.mem_iff_getElem?.mp h.1
  exact ⟨i,entryAt_eq.mpr ⟨hi,h.2⟩⟩

/-- All successful lookups fit the length of the list. -/
theorem lookup_lt {α : Type} {xs : List α} {i a} (h : xs[i]? = some a) : i < xs.length := by
  by_contra! ge
  simp [List.getElem?_eq_none ge] at h

/-- A member is bounded by the largest natural in its list, with zero for the empty list. -/
theorem le_fold {n : Nat} {xs : List Nat} (h : n ∈ xs) : n ≤ xs.foldr max 0 := by
  induction xs with
  | nil => cases h
  | cons x xs ih =>
    rcases List.mem_cons.mp h with rfl | h
    · exact Nat.le_max_left .. 
    · exact (ih h).trans (Nat.le_max_right ..)

/-- A selected word is drawn from the seed list or from a continuation list with one extra head. -/
theorem bounds_of_entry {productionList d i v p j} (h : entryAt productionList d i = some (v,p))
    (hw : j ≤ p.seeds.length) : i < indexBound productionList ∧ j < indexBound productionList := by
  have hi := lookup_lt (entryAt_eq.mp h).1
  have hm := le_fold (List.mem_map.mpr ⟨(v,p),(selected_of_entry h).1,rfl⟩ :
      p.seeds.length ∈ productionList.map (fun e => e.2.seeds.length))
  unfold indexBound
  omega

/-- A continuation list has one ordinary choice followed by at most the entry's seeds. -/
theorem continuation_index {seeds : List (Seed Vertex)} {zero tail j w}
    (h : (continuations zero tail seeds)[j]? = some w) : j ≤ seeds.length := by
  have hh := lookup_lt h
  unfold continuations at hh
  split at hh <;> simp at hh <;> omega

/-- Successful evaluation yields a route at the selector height, with all indices in range. -/
theorem run_sound {productionList d} (s : Selector) {v r} (h : run productionList d s = some (v,r)) :
    r ∈ evaluate productionList d s.height v ∧ s.IndicesBelow (indexBound productionList) := by
  induction s generalizing v r with
  | hyp i j =>
    unfold run at h
    split at h <;> try contradiction
    rename_i x seeds entry
    obtain ⟨seed, hs, eq⟩ := Option.map_eq_some_iff.mp h
    cases eq
    have b := bounds_of_entry entry (j := j) (Nat.le_of_lt (lookup_lt hs))
    exact ⟨(mem_step_iff ..).mpr (.hyp (selected_of_entry entry)
      (List.mem_iff_getElem?.mpr ⟨j,hs⟩)), b⟩
  | intro i j p ih =>
    unfold run at h
    split at h <;> try contradiction
    rename_i x a u seeds y input entry sub
    split at h <;> try contradiction
    rename_i place
    subst y
    simp only [bind, Option.bind_eq_some_iff, pure, 
      Option.some.injEq] at h
    obtain ⟨tail,hc,w,hw,eq⟩ := h
    cases eq
    obtain ⟨hr,hp⟩ := ih sub
    have b := bounds_of_entry entry (j := j) (continuation_index hw)
    exact ⟨(mem_step_iff ..).mpr (.intro (selected_of_entry entry) hr hc
      (List.mem_iff_getElem?.mpr ⟨j,hw⟩)), b.1,b.2,hp⟩
  | elim i j p q ihm ihn =>
    unfold run at h
    split at h <;> try contradiction
    rename_i x u z seeds y rm f rn entry sm sn
    split at h <;> try contradiction
    rename_i places
    obtain ⟨py,pf⟩ := places
    subst y
    subst f
    simp only [bind, Option.bind_eq_some_iff] at h
    obtain ⟨tail,hc,other,hd,h⟩ := h
    split at h <;> try contradiction
    rename_i same
    subst other
    simp only [ Option.bind_eq_some_iff, pure, 
      Option.some.injEq] at h
    obtain ⟨w,hw,eq⟩ := h
    cases eq
    obtain ⟨hm,hp⟩ := ihm sm
    obtain ⟨hn,hq⟩ := ihn sn
    have b := bounds_of_entry entry (j := j) (continuation_index hw)
    exact ⟨(mem_step_iff ..).mpr (.elim (selected_of_entry entry)
      (evaluate_mono _ _ _ _ (Nat.le_max_left ..) _ hm)
      (evaluate_mono _ _ _ _ (Nat.le_max_right ..) _ hn) hc hd
      (List.mem_iff_getElem?.mpr ⟨j,hw⟩)),b.1,b.2,hp,hq⟩

/-- The route of a successful selector occurs in the table evaluation at its height. -/
theorem run_mem_evaluate {productionList d s v r} (h : run productionList d s = some (v,r)) :
    r ∈ evaluate productionList d s.height v := (run_sound s h).1

/-- Every index used anywhere in a successful selector fits the table's explicit bound. -/
theorem run_indices_bounded {productionList d s} (h : run productionList d s ≠ none) : s.IndicesBelow (indexBound productionList) := by
  obtain ⟨⟨v,r⟩,hr⟩ := Option.ne_none_iff_exists'.mp h
  exact (run_sound s hr).2

/-- Every route at finite fuel has a selector whose height fits that fuel. -/
theorem evaluate_has_selector {productionList d fuel v r} (h : r ∈ evaluate productionList d fuel v) :
    ∃ s : Selector, s.height ≤ fuel ∧ run productionList d s = some (v,r) := by
  induction fuel generalizing v r with
  | zero => cases h
  | succ fuel ih =>
    cases (mem_step_iff ..).mp h with
    | hyp selected member =>
      obtain ⟨i,hi⟩ := entry_of_selected selected
      obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp member
      exact ⟨.hyp i j,by simp [Selector.height],by simp [run,hi,hj]⟩
    | intro selected input hc word =>
      obtain ⟨i,hi⟩ := entry_of_selected selected
      obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp word
      obtain ⟨s,hs,hr⟩ := ih input
      exact ⟨.intro i j s,by simpa [Selector.height] using hs,by simp [run,hi,hr,hc,hj]⟩
    | elim selected left right hc hd word =>
      obtain ⟨i,hi⟩ := entry_of_selected selected
      obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp word
      obtain ⟨s,hs,hr⟩ := ih left
      obtain ⟨q,hq,hb⟩ := ih right
      exact ⟨.elim i j s q,by simp [Selector.height,hs,hq],by simp [run,hi,hr,hb,hc,hd,hj]⟩

/-- At a listed vertex of a well-formed graph the standard fuel suffices for every selector witness. -/
theorem bounded_selector {productionList d fuel v r} (wf : DLDS.Flow.WellFormed d) (listed : v ∈ d.NODES)
    (member : r ∈ evaluate productionList d fuel v) :
    ∃ s : Selector, s.height ≤ stdFuel d ∧ run productionList d s = some (v,r) := by
  apply evaluate_has_selector
  let n := max fuel (stdFuel d)
  have larger := evaluate_mono productionList d fuel n (Nat.le_max_left ..) v member
  have above : countAbove d v < stdFuel d := by
    have upper := countAbove_le d v
    unfold stdFuel
    omega
  have fixed := DLDS.Flow.kernel_fixed_eq_evaluate (kernel productionList) d wf
    (evaluate productionList d (stdFuel d)) (fun u hu => (DLDS.Flow.kernel_standard_fixed _ _ wf u hu).symm)
    n v listed (lt_of_lt_of_le above (Nat.le_max_right ..))
  exact fixed.symm ▸ larger

/-- Selectors and relational readings realize exactly the same vertex and route pairs. -/
theorem run_iff_yields {productionList d v r} :
    (∃ s, run productionList d s = some (v,r)) ↔ ∃ k, vertex k = v ∧ Yields productionList d k r := by
  constructor
  · rintro ⟨s,h⟩
    exact evaluateAt_payload _ _ _ _ _ (run_mem_evaluate h)
  · rintro ⟨k,rfl,h⟩
    obtain ⟨n,hn⟩ := payload_eventually h
    obtain ⟨s,_,hr⟩ := evaluate_has_selector (hn n le_rfl)
    exact ⟨s,hr⟩


/-- Reject exactly a successful selector with an open route at a listed terminal vertex. -/
def selectorTest (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (s : Selector) : Bool :=
  match run productionList d s with
  | none => true
  | some (v,r) => !(d.NODES.contains v && (Graph.neighborhood.outgoing v d).isEmpty &&
      !(r.1.isEmpty && r.2.isEmpty))

/-- A rejected selector identifies its listed root and an open dependency or residual word there. -/
theorem selectorTest_false_iff {productionList d s} :
    selectorTest productionList d s = false ↔ ∃ v r, run productionList d s = some (v,r) ∧ v ∈ d.NODES ∧
      (Graph.neighborhood.outgoing v d).isEmpty = true ∧ (r.1 ≠ [] ∨ r.2 ≠ []) := by
  cases h : run productionList d s with
  | none => simp [selectorTest,h]
  | some value =>
    rcases value with ⟨v,r⟩
    simp [selectorTest,h,and_assoc]
    tauto

/-- Existential failure of the computable test is equivalent to failure of the relational reading test. -/
theorem failing_selector_iff_reading {productionList d} :
    (∃ s, selectorTest productionList d s = false) ↔ ∃ k, readingTest productionList d k = false := by
  constructor
  · rintro ⟨s,h⟩
    obtain ⟨v,r,hr,hv,ht,defect⟩ := selectorTest_false_iff.mp h
    obtain ⟨k,rfl,hk⟩ := run_iff_yields.mp ⟨s,hr⟩
    exact ⟨k,(readingTest_false_iff ..).mpr ⟨hv,ht,r,hk,defect⟩⟩
  · rintro ⟨k,h⟩
    obtain ⟨hv,ht,r,hk,defect⟩ := (readingTest_false_iff ..).mp h
    obtain ⟨s,hr⟩ := run_iff_yields.mpr ⟨k,rfl,hk⟩
    exact ⟨s,selectorTest_false_iff.mpr ⟨_,_,hr,hv,ht,defect⟩⟩

/-- Every selector passes for a graph valid relative to its production list. -/
theorem valid_selectors_pass {productionList d} (valid : DLDS.Flow.ValidWith productionList d) (s : Selector) :
    selectorTest productionList d s = true := by
  cases h : selectorTest productionList d s with
  | true => rfl
  | false =>
    obtain ⟨k,hk⟩ := failing_selector_iff_reading.mp ⟨s,h⟩
    simp [valid_readings_pass valid k] at hk

/-- Validity requires the domain and levels, a successful selector at each root and closure of all selectors. -/
theorem valid_iff_selectors (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) :
    DLDS.Flow.ValidWith productionList d ↔ DLDS.Flow.Domain d ∧ DLDS.Flow.UnitLevels d ∧
      (∀ v ∈ d.NODES, (Graph.neighborhood.outgoing v d).isEmpty = true →
        ∃ s r, run productionList d s = some (v,r)) ∧ ∀ s, selectorTest productionList d s = true := by
  constructor
  · intro valid
    obtain ⟨domain,levels,roots,_⟩ := (valid_iff_readings ..).mp valid
    refine ⟨domain,levels,?_,valid_selectors_pass valid⟩
    intro v hv ht
    obtain ⟨k,hv',r,hr⟩ := roots v hv ht
    obtain ⟨s,hs⟩ := run_iff_yields.mpr ⟨k,hv',hr⟩
    exact ⟨s,r,hs⟩
  · rintro ⟨domain,levels,roots,pass⟩
    apply (valid_iff_readings ..).mpr
    refine ⟨domain,levels,?_,?_⟩
    · intro v hv ht
      obtain ⟨s,r,h⟩ := roots v hv ht
      obtain ⟨k,eq,hk⟩ := run_iff_yields.mp ⟨s,h⟩
      exact ⟨k,eq,r,hk⟩
    · intro k
      cases h : readingTest productionList d k with
      | true => rfl
      | false =>
        obtain ⟨s,hs⟩ := failing_selector_iff_reading.mpr ⟨k,h⟩
        simp [pass s] at hs

/-- Any selector failure on a well-formed graph has a witness of at most standard fuel height. -/
theorem failing_selector_bounded {productionList d} (wf : DLDS.Flow.WellFormed d)
    (fails : ∃ s, selectorTest productionList d s = false) :
    ∃ s : Selector, s.height ≤ stdFuel d ∧ selectorTest productionList d s = false := by
  obtain ⟨s,h⟩ := fails
  obtain ⟨v,r,hr,hv,ht,defect⟩ := selectorTest_false_iff.mp h
  obtain ⟨q,bound,hq⟩ := bounded_selector wf hv (run_mem_evaluate hr)
  exact ⟨q,bound,selectorTest_false_iff.mpr ⟨v,r,hq,hv,ht,defect⟩⟩


end DLDS.Search.ReadingSelectors
