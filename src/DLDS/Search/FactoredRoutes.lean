import DLDS.Search.ReadingAtoms

namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared DLDS.Search.Circuit.Permitted DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
open Factoring

/-- Fieldwise allowance for ordinary route slots and their continued seeds. -/
def ordinaryAllowance (F I : Nat) := 32+(I+6)*(4*atomAllowance F I+16)
def continuedAllowance (F I : Nat) := (I+4)*(4*ordinaryAllowance F I+20)

/-- Both the activation expression and each payload operand fit the stated factor budget. -/
def FieldsFit {n q} (ps : Pairs n) (B : Nat) (slot : RouteSlot n q) := cost ps slot.live ≤ B ∧ ∀ i,cost ps (slot.payload i) ≤ B

private theorem pack_fits {n F I} {ps : Pairs n} {B} {live : Expr n} {mask : Fin F → Expr n} {field : Fin I → Expr n}
    (one : 1≤B) (hl : cost ps live ≤ B) (hm : ∀ i,cost ps (mask i)≤B) (hf : ∀ i,cost ps (field i)≤B) :
    FieldsFit ps B (packRouteSlot live mask field) := by
  refine ⟨hl,?_⟩
  intro j
  refine Fin.addCases (fun _ => ?_) (Fin.addCases (fun i => ?_) (fun i => ?_)) j <;> simp only [packRouteSlot,Fin.addCases_left,Fin.addCases_right]
  · exact (raw_cost ..).trans one
  · exact hm _
  · exact hf _

private theorem unary_fits {n F I} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production) (u : Use Vertex)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (s : RouteSlot n _) (a)
    (hu : u ∈ p.inputs) (hs : s ∈ inputs u.port) (zero : LiveInput s) :
    FieldsFit (ruleFactors basis d v p inputs) (ordinaryAllowance F I) (unaryRouteSlot basis d (u.edge id v) a none true s) := by
  let ps := ruleFactors basis d v p inputs
  let edge := u.edge id v
  obtain ⟨guard,valid,bit⟩ := use_factor_bounds basis d v p inputs u hu s hs zero
  have live : cost ps s.live ≤ 1 := (raw_cost ..).trans zero.1.le
  have constant : cost ps (.constant true) ≤ 1 := raw_cost ..
  have a₁ := conj_cost ps s.live (dependencyGuard basis (routeSlotMask s) edge)
  have a₂ := conj_cost ps (s.live.conj (dependencyGuard basis (routeSlotMask s) edge)) (.constant true)
  have a₃ := conj_cost ps ((s.live.conj (dependencyGuard basis (routeSlotMask s) edge)).conj (.constant true)) (consumeValid (routeSlotResidual s) (graphWords d) edge)
  change cost ps (dependencyGuard basis (routeSlotMask s) edge) ≤ _ at guard
  change cost ps (consumeValid (routeSlotResidual s) (graphWords d) edge) ≤ _ at valid
  apply pack_fits (by unfold ordinaryAllowance; omega)
  · change cost ps _ ≤ _
    unfold ordinaryAllowance; nlinarith
  · intro i; apply (raw_cost ..).trans
    unfold maskClear; split
    · change 1≤_; unfold ordinaryAllowance; omega
    · exact (zero.2 _).le.trans (Nat.zero_le _)
  · intro i; exact (bit i).trans (by unfold ordinaryAllowance; nlinarith)

private theorem binary_fits {n F I} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production) (major minor : Use Vertex)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (m s : RouteSlot n _)
    (hm : major ∈ p.inputs) (hn : minor ∈ p.inputs) (mm : m ∈ inputs major.port) (mn : s ∈ inputs minor.port)
    (zm : LiveInput m) (zn : LiveInput s) :
    FieldsFit (ruleFactors basis d v p inputs) (ordinaryAllowance F I) (binaryRouteSlot basis d (minor.edge id v) (major.edge id v) none s m) := by
  let ps := ruleFactors basis d v p inputs
  obtain ⟨mg,mv,mb⟩ := use_factor_bounds basis d v p inputs major hm m mm zm
  obtain ⟨ng,nv,nb⟩ := use_factor_bounds basis d v p inputs minor hn s mn zn
  have ml : cost ps m.live ≤ 1 := (raw_cost ..).trans zm.1.le
  have nl : cost ps s.live ≤ 1 := (raw_cost ..).trans zn.1.le
  have agreement := field_cost ps _ _ _ _ nb mb
  apply pack_fits (by unfold ordinaryAllowance; omega)
  · apply (all_cost ps _).trans
    simp only [List.length_cons,List.length_nil,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,binaryAgreement]
    dsimp only [ps] at ml nl agreement ⊢
    unfold ordinaryAllowance
    nlinarith
  · intro i; apply (raw_cost ..).trans
    simp only [mergeMasks,work_disj,routeSlotMask,zn.2,zm.2,ordinaryAllowance]; omega
  · intro i; exact (nb i).trans (by unfold ordinaryAllowance; nlinarith)

private theorem continued_fits {n F I} (basis : Fin F → Formula) (d : Graph) (ps : Pairs n) (z ss)
    (e : RouteSlot n (1+(F+I))) (fit : FieldsFit ps (ordinaryAllowance F I) e) (t) (ht : t ∈ continueRouteSlots basis d z ss e) :
    FieldsFit ps (continuedAllowance F I) t := by
  let B := ordinaryAllowance F I
  have bb : B ≤ continuedAllowance F I := by unfold continuedAllowance; change B ≤ (I+4)*(4*B+20); nlinarith
  rcases List.mem_cons.mp ht with rfl|ht
  · exact ⟨fit.1.trans bb,fun j => (fit.2 j).trans bb⟩
  obtain ⟨seed,_,rfl⟩ := List.mem_map.mp ht
  have c : cost ps (.constant z) ≤ 1 := raw_cost ..
  have f : cost ps (.constant false) ≤ 1 := raw_cost ..
  have eq := field_cost ps (routeSlotResidual e) (fun _ => .constant false) B 1 (fun j => fit.2 _) (fun j => f)
  have both := conj_cost ps e.live (.constant z)
  have endLive := conj_cost ps (e.live.conj (.constant z)) (fieldEqual (routeSlotResidual e) (fun _ => .constant false))
  have bl : cost ps e.live ≤ B := fit.1
  apply pack_fits (by unfold continuedAllowance; nlinarith)
  · change cost ps _ ≤ (I+4)*(4*B+20)
    nlinarith
  · intro j; exact (fit.2 _).trans bb
  · intro j; apply (raw_cost ..).trans; change 1≤(I+4)*(4*B+20); nlinarith

theorem rule_fields_fit {n F I} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (zero : ∀ u s,s ∈ inputs u → LiveInput s)
    (t) (ht : t ∈ ruleRouteSlots basis d inputs v p) :
    FieldsFit (ruleFactors basis d v p inputs) (continuedAllowance F I) t := by
  cases p with
  | hyp seeds =>
    obtain ⟨z,_,rfl⟩ := List.mem_map.mp ht
    constructor
    · apply (raw_cost ..).trans; change 1≤continuedAllowance F I; unfold continuedAllowance; exact Nat.one_le_iff_ne_zero.mpr (Nat.mul_ne_zero (by omega) (by omega))
    · intro i; apply (raw_cost ..).trans; change 1≤continuedAllowance F I; unfold continuedAllowance; exact Nat.one_le_iff_ne_zero.mpr (Nat.mul_ne_zero (by omega) (by omega))
  | intro a u ss =>
    obtain ⟨s,hs,ht⟩ := List.mem_flatMap.mp ht
    exact continued_fits basis d _ _ ss _ (unary_fits basis d v _ u inputs s a (by simp [Rule.inputs]) hs (zero _ _ hs)) t ht
  | elim major minor ss =>
    obtain ⟨m,hm,ht⟩ := List.mem_flatMap.mp ht
    obtain ⟨s,hs,ht⟩ := List.mem_flatMap.mp ht
    exact continued_fits basis d _ _ ss _ (binary_fits basis d v _ major minor inputs m s (by simp [Rule.inputs]) (by simp [Rule.inputs]) hm hs (zero _ _ hm) (zero _ _ hs)) t ht

/-- Tables and word dictionaries already within their layout pass through. Oversized metadata is factored into equivalent finite guards and lookups. -/
def prepareSlot {n F I} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (e : RouteSlot n (1+(F+I))) : RouteSlot n (1+(F+I)) :=
  if ([]::graphWords d).length ≤ 2^I ∧ (∀ u ∈ p.inputs,u.label.length ≤ F) then e
  else
    let ps := ruleFactors basis d v p inputs
    ⟨factor ps e.live,fun j => factor ps (e.payload j)⟩

@[simp] theorem prepare_live {n F I} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (x : RouteSlot n _) (s : DLDS.Search.Circuit.Bits) :
    (prepareSlot basis d v p inputs x).live.value s = x.live.value s := by
  unfold prepareSlot; split
  · rfl
  · exact factor_value (factors_sound basis d v p inputs) s _

@[simp] theorem prepare_payload {n F I} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (x : RouteSlot n _) (s : DLDS.Search.Circuit.Bits) (j) :
    ((prepareSlot basis d v p inputs x).payload j).value s = (x.payload j).value s := by
  unfold prepareSlot; split
  · rfl
  · exact factor_value (factors_sound basis d v p inputs) s _

def fieldAllowance (F I : Nat) := routeSlotBudget (F+2^I+2) F I + continuedAllowance F I

theorem prepared_fields {n F I} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (zero : ∀ u s,s ∈ inputs u → LiveInput s)
    (t) (ht : t ∈ ruleRouteSlots basis d inputs v p) :
    let e := prepareSlot basis d v p inputs t
    work e.live ≤ fieldAllowance F I ∧ ∀ j,work (e.payload j) ≤ fieldAllowance F I := by
  dsimp only
  unfold prepareSlot
  split
  next h =>
    have raw := rule_input_work basis d inputs v p (F+2^I) zero (fun u hu => (h.2 u hu).trans (Nat.le_add_right ..))
      (h.1.trans (Nat.le_add_left ..)) t ht
    unfold routeSlotWork at raw
    constructor
    · unfold fieldAllowance; omega
    · intro j
      have term : work (t.payload j) ≤ ∑ i, work (t.payload i) := Finset.single_le_sum (f:=fun i => work (t.payload i)) (fun _ _ => Nat.zero_le _) (Finset.mem_univ j)
      exact term.trans ((Nat.le_add_left ..).trans (raw.trans (Nat.le_add_right ..)))
  next =>
    have fit := rule_fields_fit basis d v p inputs zero t ht
    exact ⟨fit.1.trans (Nat.le_add_left ..),fun j => (fit.2 j).trans (Nat.le_add_left ..)⟩


end DLDS.Search.ReadingOracle
