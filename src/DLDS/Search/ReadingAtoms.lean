import DLDS.Search.ReadingRouteWork
import DLDS.Search.ExpressionFactoring

namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared DLDS.Search.Circuit.Permitted

private def lookupRows (I : Nat) (vs : List Bool) :=
  (List.finRange vs.length).map fun i => (BitVec.ofNat I i.val,vs.get i)

private def compactLookup {n I} (x : Fin I → Expr n) (vs : List Bool) :=
  lookupBit x (lookupRows I vs).eraseDups

private theorem compactLookup_value {n I} (x : Fin I → Expr n) (vs : List Bool) (s : DLDS.Search.Circuit.Bits) :
    (compactLookup x vs).value s = (indexedLookup x vs).value s := by
  unfold compactLookup indexedLookup; rw [lookupBit_value,lookupBit_value]
  apply Bool.eq_iff_iff.mpr; simp [List.any_eq_true,lookupRows]

private theorem compactLookup_work {n I} (x : Fin I → Expr n) (vs : List Bool) (zero : ∀ i,work (x i)=0) :
    work (compactLookup x vs) ≤ lookupAllocation (2*2^I) I := by
  unfold compactLookup; rw [lookupBit_work _ _ zero]
  apply Nat.add_le_add_right; apply Nat.mul_le_mul_right
  have nd := DLDS.Flow.Semantic.List.eraseDups_nodup' (lookupRows I vs)
  let e : BitVec I × Bool ≃ Fin (2^I) × Bool :=
    ⟨fun x => (x.1.toFin,x.2), fun x => (⟨x.1⟩,x.2),fun _ => rfl,fun _ => rfl⟩
  let t := (lookupRows I vs).eraseDups.toFinset
  have card := (t.image e).card_le_univ
  rw [Finset.card_image_of_injective _ e.injective] at card
  simpa [t,List.toFinset_card_of_nodup nd,Nat.mul_comm] using card

private def shortLabel {F} (basis : Fin F → Formula) (edge : Deduction) : List Formula :=
  (List.ofFn basis).filter (· ∈ edge.DEPENDENCY)

private def compactGuard {n F} (basis : Fin F → Formula) (mask : Fin F → Expr n) (edge : Deduction) : Expr n :=
  if ∀ f ∈ edge.DEPENDENCY, f ∈ List.ofFn basis then dependencyGuard basis mask {edge with DEPENDENCY := shortLabel basis edge}
  else .constant false

private theorem compactGuard_value {n F} (basis : Fin F → Formula) (mask : Fin F → Expr n) (edge : Deduction)
    (s : DLDS.Search.Circuit.Bits) : (compactGuard basis mask edge).value s = (dependencyGuard basis mask edge).value s := by
  let label := shortLabel basis edge
  by_cases supported : ∀ f ∈ edge.DEPENDENCY, f ∈ List.ofFn basis
  · have mem (f) : f ∈ label ↔ f ∈ edge.DEPENDENCY := by simp [label,shortLabel]; exact fun h => List.mem_ofFn.mp (supported f h)
    have emp : label.isEmpty = edge.DEPENDENCY.isEmpty := by
      apply Bool.eq_iff_iff.mpr; simp only [List.isEmpty_iff]; constructor <;> intro he <;> apply List.eq_nil_iff_forall_not_mem.mpr
      · intro f hf; have := (mem f).mpr hf; simp [he] at this
      · intro f hf; have := (mem f).mp hf; simp [he] at this
    simp only [compactGuard,if_pos supported,dependencyGuard,← show label=shortLabel basis edge from rfl,emp]
    split <;> try rfl
    simp only [Expr.value,Expr.value_all,List.all_map,Function.comp_def]
    apply congrArg₂ Bool.and
    · apply Bool.eq_iff_iff.mpr; simp only [List.all_eq_true,mem]
    · apply congrArg (List.all (List.finRange F)); funext i; simp only [mem]
  · have bad : ∃ f ∈ edge.DEPENDENCY, f ∉ List.ofFn basis := by push_neg at supported; exact supported
    obtain ⟨f,hf,hb⟩ := bad
    have ne : edge.DEPENDENCY.isEmpty = false := by simpa [List.isEmpty_iff] using (List.ne_nil_of_mem hf)
    have absent : (formulaPresent basis mask f).value s = false := by
      apply Bool.eq_false_iff.mpr
      intro active
      simp only [formulaPresent,Expr.value_any,List.any_map,List.any_eq_true,Function.comp_def] at active
      obtain ⟨i,_,h⟩ := active; by_cases eq : basis i = f
      · exact hb (List.mem_ofFn.mpr ⟨i,eq⟩)
      · simp [eq,Expr.value] at h
    have no : (Expr.all (edge.DEPENDENCY.map (formulaPresent basis mask))).value s = false := by
      apply Bool.eq_false_iff.mpr; intro h
      simp only [Expr.value_all,List.all_map,List.all_eq_true,Function.comp_def] at h
      simpa [absent] using h f hf
    rw [compactGuard,if_neg supported]
    simp only [dependencyGuard,ne,Bool.false_eq_true,if_false,Expr.value,no,Bool.false_and]

private theorem compactGuard_work {n F} (basis : Fin F → Formula) (mask : Fin F → Expr n) (edge : Deduction)
    (zero : ∀ i,work (mask i)=0) : work (compactGuard basis mask edge) ≤ guardAllocation F F := by
  unfold compactGuard; split
  · apply dependencyGuard_work_le _ _ _ _ _ zero
    exact (List.length_filter_le ..).trans_eq (List.length_ofFn ..)
  · simp [work,guardAllocation] <;> omega

open DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Flow.Routes
open Factoring

private def lookupPair {n I} (input : Fin I → Expr n) (values : List Bool) : Expr n × Expr n :=
  (indexedLookup input values,compactLookup input values)

def useFactors {n F I} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (u : Use Vertex)
    (s : RouteSlot n (1+(F+I))) : Pairs n :=
  let edge := u.edge id v
  let mask := routeSlotMask s
  let field := routeSlotResidual s
  let words := []::graphWords d
  (dependencyGuard basis mask edge,compactGuard basis mask edge) ::
    lookupPair field (words.map (fun a => (consume edge a).isSome)) ::
      List.ofFn (fun bit : Fin I => lookupPair field (words.map (fun a =>
        (BitVec.ofNat I (((consume edge a).map (words.idxOf ·)).getD 0)).getLsbD bit.val)))

def ruleFactors {n F I} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) : Pairs n :=
  p.inputs.flatMap (fun u => (inputs u.port).flatMap (useFactors basis d v u))

/-- Soundness of `factors` under the hypotheses in the statement. -/
theorem factors_sound {n F I} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) : Sound (ruleFactors basis d v p inputs) := by
  intro pair hp state
  obtain ⟨u,hu,s',hs,he⟩ := (by simpa only [ruleFactors,List.mem_flatMap] using hp : ∃ u ∈ p.inputs, ∃ e ∈ inputs u.port, pair ∈ useFactors basis d v u e)
  simp only [useFactors,List.mem_cons,List.mem_ofFn] at he
  rcases he with rfl | rfl | ⟨i,rfl⟩
  · exact (compactGuard_value ..).symm
  · exact (compactLookup_value ..).symm
  · exact (compactLookup_value ..).symm

/-- One factor budget covers the two possible Boolean outputs at each finite word index and a label drawn from the formula basis. -/
def atomAllowance (F I : Nat) := guardAllocation F F + lookupAllocation (2*2^I) I + 4

theorem use_factor_bounds {n F I} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (u : Use Vertex) (hu : u ∈ p.inputs)
    (s : RouteSlot n (1+(F+I))) (hs : s ∈ inputs u.port) (zero : LiveInput s) :
    let ps := ruleFactors basis d v p inputs
    let edge := u.edge id v
    cost ps (dependencyGuard basis (routeSlotMask s) edge) ≤ atomAllowance F I ∧
    cost ps (consumeValid (routeSlotResidual s) (graphWords d) edge) ≤ atomAllowance F I ∧
    ∀ j, cost ps (consumeBit (routeSlotResidual s) (graphWords d) edge j) ≤ atomAllowance F I := by
  dsimp only
  have liftMember (q) (hq : q ∈ useFactors basis d v u s) : q ∈ ruleFactors basis d v p inputs :=
    List.mem_flatMap.mpr ⟨u,hu,List.mem_flatMap.mpr ⟨s,hs,hq⟩⟩
  let edge := u.edge id v
  let x := routeSlotResidual s
  let mask := routeSlotMask s
  let ps := ruleFactors basis d v p inputs
  have z j : work (x j)=0 := zero.2 _
  constructor
  · apply (hit_cost ps _ (compactGuard basis mask edge) (liftMember _ (List.mem_cons_self))).trans
    exact (compactGuard_work basis mask edge (fun i => zero.2 _)).trans (by unfold atomAllowance; omega)
  constructor
  · unfold consumeValid
    apply (hit_cost ps _ (compactLookup x _) (liftMember _ (List.mem_cons_of_mem _ List.mem_cons_self))).trans
    exact (compactLookup_work x _ z).trans (by unfold atomAllowance; omega)
  · intro j; unfold consumeBit
    apply (hit_cost ps _ (compactLookup x _) (liftMember _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_ofFn.mpr ⟨j,rfl⟩))))).trans
    exact (compactLookup_work x _ z).trans (by unfold atomAllowance; omega)


end DLDS.Search.ReadingOracle
