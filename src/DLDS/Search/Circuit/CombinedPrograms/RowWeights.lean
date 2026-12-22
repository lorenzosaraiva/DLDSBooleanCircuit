import DLDS.Search.Circuit.CombinedPrograms.InstructionWork

namespace DLDS.Search.Circuit.Shared.InstructionWeight

variable (w : InstructionWeight)

def field (width : Nat) := w.constant true + width*(4*w.conj+5*w.neg)
def suppression (width : Nat) := w.field width + 2*w.conj + w.neg
def cell (width : Nat) := w.field width + 7*w.conj + 8*w.neg
def emptyRow (k : Nat) := w.constant true + k*(w.conj+w.neg)

def pairs (n : Nat) := n*(n-1)/2
def triangle (n : Nat) := n*(n+1)/2

theorem triangle_succ (n : Nat) : triangle (n+1) = triangle n + (n+1) := by
  unfold triangle
  rw [show (n+1)*(n+1+1) = n*(n+1) + (n+1)*2 by ring, Nat.add_mul_div_right _ _ (by decide : 0<2)]

theorem pairs_succ (n : Nat) : pairs (n+1) = pairs n + n := by
  cases n with
  | zero => rfl
  | succ n =>
    have h := triangle_succ n
    simp only [pairs,Nat.add_sub_cancel,triangle] at *
    simpa only [Nat.mul_comm] using h

theorem disj_total {n} (x y : Expr n) : w.expressionWeight (x.disj y) =
    w.expressionWeight x + w.expressionWeight y + w.conj + 3*w.neg := by simp [Expr.disj,expressionWeight]; omega

theorem equivalent_total {n} (x y : Expr n) : w.expressionWeight (x.equivalent y) =
    2*w.expressionWeight x + 2*w.expressionWeight y + 3*w.conj + 5*w.neg := by
  simp only [Expr.equivalent,disj_total,expressionWeight]; omega

theorem choose_total {n} (x y z : Expr n) : w.expressionWeight (x.choose y z) =
    2*w.expressionWeight x + w.expressionWeight y + w.expressionWeight z + 3*w.conj + 4*w.neg := by
  simp only [Expr.choose,disj_total,expressionWeight]; omega

theorem all_total {n} (es : List (Expr n)) :
    w.expressionWeight (Expr.all es) = w.constant true + es.length*w.conj + (es.map w.expressionWeight).sum := by
  induction es with
  | nil => simp [Expr.all,expressionWeight]
  | cons e es ih =>
    change w.expressionWeight e + w.expressionWeight (Expr.all es) + w.conj = _
    rw [ih]
    simp only [List.length_cons,Nat.add_mul,one_mul,List.map_cons,List.sum_cons]
    omega

theorem reference_total {scope x : Nat} (h : x < scope) : w.expressionWeight (reference scope x) = 0 := by
  simp [reference,h,expressionWeight]

theorem field_total {width scope} (a b : Registers width) (ha : a.Bounded scope) (hb : b.Bounded scope) :
    w.expressionWeight (fieldEqual (a.expressions scope).payload (b.expressions scope).payload) = w.field width := by
  simp only [fieldEqual,all_total,List.length_map,List.length_finRange,List.map_map,Function.comp_def]
  have eq : (List.finRange width).map (fun i => w.expressionWeight
      (((a.expressions scope).payload i).equivalent ((b.expressions scope).payload i))) =
      List.replicate width (3*w.conj+5*w.neg) := by
    apply List.ext_getElem
    · simp
    · intro i hi hj
      simp only [List.getElem_map,List.getElem_replicate,equivalent_total,Registers.expressions]
      rw [reference_total w (ha.2 _),reference_total w (hb.2 _)]
      omega
  rw [eq,List.sum_replicate_nat]
  unfold field
  ring

theorem suppression_total {width scope} (a b : Registers width) (ha : a.Bounded scope) (hb : b.Bounded scope) :
    w.slotWeight (suppress (a.expressions scope) (b.expressions scope)) = w.suppression width := by
  simp only [slotWeight,suppress,expressionWeight]
  rw [field_total w a b ha hb]
  simp only [Registers.expressions,
    reference_total w ha.1,reference_total w hb.1,fun i => reference_total w (hb.2 i),Finset.sum_const_zero,suppression]
  omega

theorem suppress_total {width} (base : Nat) (pivot : Registers width) (es : List (Registers width)) (code : Store)
    (hp : pivot.Bounded (base+code.size)) (he : Bounded es (base+code.size)) :
    w.total base (suppressRegisters base pivot es code).2 = w.total base code + es.length*w.suppression width := by
  simp only [suppressRegisters,slots_total w _ _ _ (Nat.le_refl _),List.map_map,Function.comp_def]
  have same := List.map_eq_replicate_iff.mpr (fun e member => suppression_total w pivot e hp (he e member))
  rw [same,List.sum_replicate_nat]

theorem flags_total {width} (base fuel : Nat) (es : List (Registers width)) (code : Store)
    (bound : Bounded es (base+code.size)) (enough : es.length ≤ fuel) :
    w.total base (firstFlags base fuel es code).2 = w.total base code + pairs es.length * w.suppression width := by
  induction fuel generalizing es code with
  | zero =>
    have : es = [] := List.length_eq_zero_iff.mp (by omega)
    subst es; simp [firstFlags,pairs]
  | succ fuel ih =>
    cases es with
    | nil => simp [firstFlags,pairs]
    | cons a es =>
      have ha := bound a (by simp)
      have he : Bounded es (base+code.size) := fun e h => bound e (by simp [h])
      have after := (suppressRegisters_correct base a es code (fun _ => false) ha he).2.1
      have cost := ih _ _ after (by rw [suppressRegisters_length]; simpa using enough)
      simp only [firstFlags,List.length_cons,pairs_succ]
      rw [cost,suppress_total w _ _ _ _ ha he,suppressRegisters_length]
      ring

theorem empty_total {width} (scope) (es : List (Registers width)) (h : Bounded es scope) :
    w.expressionWeight (emptyExpression scope es) = w.emptyRow es.length := by
  simp only [emptyExpression,all_total,List.length_map,List.map_map,Function.comp_def]
  have same : es.map (fun e => w.expressionWeight ((reference scope e.live).neg)) = List.replicate es.length w.neg := by
    apply List.map_eq_replicate_iff.mpr
    intro e he
    simp [expressionWeight,reference_total w (h e he).1]
  rw [same,List.sum_replicate_nat]
  unfold emptyRow
  ring

theorem cellExpression_total {width} (scope) (a b : Registers width) (diagonal right below : Nat)
    (ha : a.Bounded scope) (hb : b.Bounded scope)
    (hd : diagonal < scope) (hr : right < scope) (hl : below < scope) :
    w.expressionWeight (cellExpression scope a b diagonal right below) = w.cell width := by
  simp only [cellExpression,choose_total,expressionWeight,field_total w a b ha hb,
    reference_total w ha.1, reference_total w hb.1,reference_total w hd,reference_total w hr,reference_total w hl,cell]
  omega

theorem orderedRow_total {width : Nat} (base : Nat) (head : Registers width)
    (right : List (Registers width)) (below : Fin (right.length + 1) → Nat) (last : Nat) (code : Store)
    (headBound : head.Bounded (base + code.size)) (rightBounds : Bounded right (base + code.size))
    (belowBounds : WireBounds below (base + code.size)) (lastBound : last < base + code.size) :
    w.total base (orderedRow base head right below last code).2 = w.total base code + right.length * w.cell width := by
  induction right generalizing code with
  | nil => simp [orderedRow]
  | cons other tail ih =>
    have tailBounds : Bounded tail (base + code.size) := fun e h => rightBounds e (by simp [h])
    have recursiveBound := ih (fun i => below i.succ) code headBound tailBounds (fun i => belowBounds i.succ) lastBound
    have tailCorrect := orderedRow_correct base head tail (fun i => below i.succ) last code
      (fun _ => false) headBound tailBounds (fun i => belowBounds i.succ) lastBound
    have grow := Nat.add_le_add_left tailCorrect.1.size_le base
    simp only [orderedRow, List.length_cons]
    rw [expression_total w base _ _ (Nat.le_refl _)]
    rw [cellExpression_total w _ _ _ _ _ _ (Registers.weaken head headBound grow)
      (Registers.weaken other (rightBounds other (by simp)) grow)
      (lt_of_lt_of_le (belowBounds 1) grow) (tailCorrect.2.1 0) (lt_of_lt_of_le (belowBounds 0) grow), recursiveBound]
    ring

private theorem suffixEmpty (r : Nat) :
    (∑ i : Fin (r+1), w.emptyRow (r-i.val)) =
       (r+1)*w.constant true + triangle r*(w.conj+w.neg) := by
  induction r with
  | zero => simp [emptyRow,triangle]
  | succ r ih =>
    rw [Fin.sum_univ_succ]
    change w.emptyRow (r+1-0) + (∑ i : Fin (r+1), w.emptyRow (r+1-(i.val+1))) = _
    simp only [Nat.sub_zero,Nat.add_sub_add_right]
    rw [ih,triangle_succ]
    unfold emptyRow
    ring

theorem ordered_total {width : Nat} (base : Nat) (left right : List (Registers width))
    (code : Store) (lb : Bounded left (base+code.size)) (rb : Bounded right (base+code.size)) :
    w.total base (ordered base left right code).2 = w.total base code +
      (right.length+1+left.length)*w.constant true +
      (triangle right.length+triangle left.length)*(w.conj+w.neg) + left.length*right.length*w.cell width := by
  unfold ordered
  induction left generalizing code with
  | nil =>
    simp only [orderedProductions,vector_total w _ _ _ _ (Nat.le_refl _)]
    simp_rw [empty_total w _ _ (fun e h => rb e (List.mem_of_mem_drop h)),List.length_drop]
    rw [suffixEmpty]
    simp [triangle]
    ring
  | cons head tail ih =>
    have tb : Bounded tail (base+code.size) := fun e h => lb e (by simp [h])
    have cost := ih code tb rb
    have bc := orderedProductions_correct base tail right code (fun _ => false) tb rb
    have lb' := Bounded.weaken lb (Nat.add_le_add_left bc.1.size_le base)
    have lc := expression_correct base
      (emptyExpression (base+(orderedProductions base tail right code).2.size) (head::tail))
      (orderedProductions base tail right code).2 (by omega) (fun _ => false)
    have grow := Nat.add_le_add_left (bc.1.trans lc.1).size_le base
    have row := orderedRow_total w base head right (orderedProductions base tail right code).1 _ _
      (Registers.weaken head (lb head (by simp)) grow) (Bounded.weaken rb grow)
      (fun i => lt_of_lt_of_le (bc.2.1 i) (Nat.add_le_add_left lc.1.size_le base)) lc.2.1
    dsimp only [orderedProductions]
    rw [row,expression_total w _ _ _ (Nat.le_refl _),empty_total w _ _ lb',cost]
    simp only [List.length_cons,triangle_succ,emptyRow]
    ring

end DLDS.Search.Circuit.Shared.InstructionWeight
