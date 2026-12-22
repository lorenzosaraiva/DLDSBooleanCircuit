import Mathlib.Data.List.Nodup
import Mathlib.Data.Nat.SuccPred
import DLDS.Graph.DeductionGraph

 

section
 


namespace DLDS.Flow.Routes

/-- A dependency set: the hypotheses still open, as a list of formulas. -/
abbrev Dep        := List Formula
/-- The colours of the deduction edges that a route still has to follow, in order. -/
abbrev ColourPath := List Nat
/-- A route: the open hypotheses of one derivation and the colour path it still has to follow. -/
abbrev _root_.DLDS.Flow.Routes.Route   := Dep × ColourPath


/-- The union of two dependency sets, in normal form. -/
def mergeDependencies (a b : Dep) : Dep := _root_.DLDS.Flow.normalizeDep (a ++ b)

/-- Removes a formula from a dependency set, in normal form. -/
def depRemove (a : Dep) (φ : Formula) : Dep :=
  _root_.DLDS.Flow.normalizeDep (List.removeAll a [φ])

/-- Decides whether two dependency lists have the same elements. -/
def depSetEq (a b : Dep) : Bool :=
  a.all (fun x => b.any (fun y => y = x)) &&
  b.all (fun x => a.any (fun y => y = x))


lemma Formula.lt_irrefl : ∀ formula : Formula, ¬ formula < formula := by
  intro formula
  induction formula with
  | atom symbol =>
      simp [LT.lt, Formula.lt]
  | implication antecedent consequent ihAntecedent ihConsequent =>
      simp only [LT.lt, Formula.lt]
      rintro (h | ⟨_, h⟩)
      · exact ihAntecedent h
      · exact ihConsequent h

lemma Formula.lt_trans : ∀ {left middle right : Formula},
    left < middle → middle < right → left < right := by
  intro left middle right hLeftMiddle hMiddleRight
  induction left generalizing middle right with
  | atom leftSymbol =>
      cases middle with
      | atom middleSymbol =>
          cases right with
          | atom rightSymbol =>
              exact Std.TransCmp.lt_trans hLeftMiddle hMiddleRight
          | implication _ _ => trivial
      | implication _ _ =>
          cases right with
          | atom _ => contradiction
          | implication _ _ => trivial
  | implication leftAnt leftCon ihAnt ihCon =>
      cases middle with
      | atom _ => contradiction
      | implication middleAnt middleCon =>
          cases right with
          | atom _ => contradiction
          | implication rightAnt rightCon =>
              simp only [LT.lt, Formula.lt] at hLeftMiddle hMiddleRight ⊢
              rcases hLeftMiddle with hLeftMiddle | ⟨rfl, hLeftMiddle⟩
              · rcases hMiddleRight with hMiddleRight | ⟨rfl, _⟩
                · exact Or.inl (ihAnt hLeftMiddle hMiddleRight)
                · exact Or.inl hLeftMiddle
              · rcases hMiddleRight with hMiddleRight | ⟨rfl, hMiddleRight⟩
                · exact Or.inl hMiddleRight
                · exact Or.inr ⟨rfl, ihCon hLeftMiddle hMiddleRight⟩

lemma Formula.lt_trichotomy : ∀ left right : Formula,
    left < right ∨ left = right ∨ right < left := by
  intro left
  induction left with
  | atom leftSymbol =>
      intro right
      cases right with
      | atom rightSymbol =>
          cases h : compare leftSymbol rightSymbol with
          | lt => exact Or.inl h
          | eq =>
              exact Or.inr (Or.inl (by
                apply congrArg Formula.atom
                exact Std.LawfulEqOrd.eq_of_compare h))
          | gt => exact Or.inr (Or.inr (Std.OrientedCmp.lt_of_gt h))
      | implication _ _ => exact Or.inl trivial
  | implication leftAnt leftCon ihAnt ihCon =>
      intro right
      cases right with
      | atom _ => exact Or.inr (Or.inr trivial)
      | implication rightAnt rightCon =>
          rcases ihAnt rightAnt with h | h | h
          · exact Or.inl (Or.inl h)
          · subst rightAnt
            rcases ihCon rightCon with h | h | h
            · exact Or.inl (Or.inr ⟨rfl, h⟩)
            · exact Or.inr (Or.inl (by simp [h]))
            · exact Or.inr (Or.inr (Or.inr ⟨rfl, h⟩))
          · exact Or.inr (Or.inr (Or.inl h))

lemma Formula.lt_asymm {left right : Formula} (h : left < right) :
    ¬ right < left := by
  intro reverse
  exact _root_.DLDS.Flow.Routes.Formula.lt_irrefl left (_root_.DLDS.Flow.Routes.Formula.lt_trans h reverse)

lemma Formula.le_total (left right : Formula) :
    (left < right ∨ left = right) ∨ (right < left ∨ right = left) := by
  rcases _root_.DLDS.Flow.Routes.Formula.lt_trichotomy left right with h | h | h
  · exact Or.inl (Or.inl h)
  · exact Or.inl (Or.inr h)
  · exact Or.inr (Or.inl h)

lemma Formula.le_trans {left middle right : Formula} :
    (left < middle ∨ left = middle) →
    (middle < right ∨ middle = right) →
    (left < right ∨ left = right) := by
  rintro (hLeftMiddle | rfl) (hMiddleRight | rfl)
  · exact Or.inl (_root_.DLDS.Flow.Routes.Formula.lt_trans hLeftMiddle hMiddleRight)
  · exact Or.inl hLeftMiddle
  · exact Or.inl hMiddleRight
  · exact Or.inr rfl

lemma Formula.le_antisymm {left right : Formula} :
    (left < right ∨ left = right) →
    (right < left ∨ right = left) → left = right := by
  rintro (hLeftRight | rfl) (hRightLeft | hRightLeft)
  · exact (_root_.DLDS.Flow.Routes.Formula.lt_asymm hLeftRight hRightLeft).elim
  · exact hRightLeft.symm
  · rfl
  · rfl

lemma Formula.leB_total (left right : Formula) :
    (Formula.leB left right || Formula.leB right left) = true := by
  simp only [Formula.leB, decide_eq_true_eq, Bool.or_eq_true]
  exact _root_.DLDS.Flow.Routes.Formula.le_total left right

lemma Formula.leB_trans (left middle right : Formula)
    (hLeftMiddle : Formula.leB left middle = true)
    (hMiddleRight : Formula.leB middle right = true) :
    Formula.leB left right = true := by
  simp only [Formula.leB, decide_eq_true_eq] at hLeftMiddle hMiddleRight ⊢
  exact _root_.DLDS.Flow.Routes.Formula.le_trans hLeftMiddle hMiddleRight

lemma Formula.leB_antisymm {left right : Formula}
    (hLeftRight : Formula.leB left right = true)
    (hRightLeft : Formula.leB right left = true) : left = right := by
  simp only [Formula.leB, decide_eq_true_eq] at hLeftRight hRightLeft
  exact _root_.DLDS.Flow.Routes.Formula.le_antisymm hLeftRight hRightLeft

/-- A dependency list is canonical when it has no repetitions and is sorted by the structural formula order. -/
def CanonicalDep (dependency : Dep) : Prop :=
  dependency.Nodup ∧
    dependency.Pairwise (fun left right => Formula.leB left right = true)

private lemma nodup_eraseDups_formula : ∀ dependency : Dep,
    dependency.eraseDups.Nodup
  | [] => by simp
  | formula :: rest => by
      rw [List.eraseDups_cons]
      constructor
      · intro candidate hCandidate hEq
        rw [List.mem_eraseDups, List.mem_filter] at hCandidate
        subst candidate
        simp at hCandidate
      · exact nodup_eraseDups_formula
          (rest.filter fun candidate => !candidate == formula)
termination_by dependency => dependency.length
decreasing_by
  simpa using List.length_filter_le
    (fun candidate => !candidate == formula) rest

/-- Normalization produces the unique sorted, duplicate-free representation. -/
theorem normalizeDep_canonical (dependency : Dep) :
    CanonicalDep (_root_.DLDS.Flow.normalizeDep dependency) := by
  constructor
  · exact List.nodup_mergeSort.mpr (nodup_eraseDups_formula dependency)
  · exact List.pairwise_mergeSort _root_.DLDS.Flow.Routes.Formula.leB_trans _root_.DLDS.Flow.Routes.Formula.leB_total _

@[simp] theorem normalizeDep_nil : _root_.DLDS.Flow.normalizeDep [] = [] := by
  simp [_root_.DLDS.Flow.normalizeDep]

@[simp] theorem normalizeDep_singleton (formula : Formula) :
    _root_.DLDS.Flow.normalizeDep [formula] = [formula] := by
  unfold _root_.DLDS.Flow.normalizeDep
  rw [show [formula].eraseDups = [formula] by rfl,
    List.mergeSort_singleton]

@[simp] theorem mem_normalizeDep {formula : Formula} {dependency : Dep} :
    formula ∈ _root_.DLDS.Flow.normalizeDep dependency ↔ formula ∈ dependency := by
  exact (List.mergeSort_perm dependency.eraseDups Formula.leB).mem_iff.trans
    List.mem_eraseDups

theorem mergeDependencies_canonical (left right : Dep) :
    CanonicalDep (mergeDependencies left right) := by
  exact normalizeDep_canonical _

theorem depRemove_canonical (dependency : Dep) (formula : Formula) :
    CanonicalDep (depRemove dependency formula) := by
  exact normalizeDep_canonical _

lemma depSetEq_eq_true_iff (left right : Dep) :
    depSetEq left right = true ↔
      ∀ formula, formula ∈ left ↔ formula ∈ right := by
  simp only [depSetEq, Bool.and_eq_true, List.all_eq_true, List.any_eq_true]
  constructor
  · rintro ⟨hLeft, hRight⟩ formula
    constructor
    · intro hFormula
      obtain ⟨candidate, hCandidate, hEq⟩ := hLeft formula hFormula
      have hEq' : candidate = formula := of_decide_eq_true hEq
      simpa [hEq'] using hCandidate
    · intro hFormula
      obtain ⟨candidate, hCandidate, hEq⟩ := hRight formula hFormula
      have hEq' : candidate = formula := of_decide_eq_true hEq
      simpa [hEq'] using hCandidate
  · intro hMembership
    constructor
    · intro formula hFormula
      exact ⟨formula, (hMembership formula).mp hFormula, by simp⟩
    · intro formula hFormula
      exact ⟨formula, (hMembership formula).mpr hFormula, by simp⟩

/-- On canonical dependency lists, the setwise equality used throughout the
Flow predicates coincides with structural list equality. -/
theorem canonicalDep_eq_of_depSetEq {left right : Dep}
    (hLeft : CanonicalDep left) (hRight : CanonicalDep right)
    (hSetEq : depSetEq left right = true) : left = right := by
  have hMembership := (depSetEq_eq_true_iff left right).mp hSetEq
  have hPermutation : left.Perm right :=
    (List.perm_ext_iff_of_nodup hLeft.1 hRight.1).mpr hMembership
  exact List.Perm.eq_of_pairwise
    (fun first second _ _ hFirstSecond hSecondFirst =>
      _root_.DLDS.Flow.Routes.Formula.leB_antisymm hFirstSecond hSecondFirst)
    hLeft.2 hRight.2 hPermutation


/-- Deductive predecessors of `v` across ONE edge (any colour), deduplicated. -/
def predsOf (d : Graph) (v : Vertex) : List Vertex :=
  ((d.EDGES.filter (fun e => e.END = v)).map (·.START)).eraseDups

def edgesBetween (d : Graph) (u v : Vertex) : List Deduction :=
  d.EDGES.filter (fun e => e.START = u ∧ e.END = v)

/-- The unique outgoing deduction edge of `v` with colour `c`, if any. -/
def edgeOfColour (d : Graph) (v : Vertex) (c : Nat) : Option Deduction :=
  (d.EDGES.filter (fun e => e.START = v ∧ e.COLOUR = c)).head?

def ancestorsInto (d : Graph) (v : Vertex) : List Ancestral :=
  d.PATHS.filter (fun a => a.END = v)


def Pre (d : Graph) (w : Vertex) : List Vertex :=
  go (d.NODES.length + 1) [w] []
where
  go : Nat → List Vertex → List Vertex → List Vertex
  | 0,        _,        acc => acc
  | fuel + 1, frontier, acc =>
      let fresh := ((frontier.flatMap (predsOf d)).eraseDups).filter
        (fun u => !(acc.any (fun a => a = u)))
      if fresh.isEmpty then acc
      else go fuel fresh (acc ++ fresh)


/-- Crossing edge `e` consumes the residual head: colour `o` consumes head `o`; a colour-0 edge also accepts the empty residual (default route). -/
def consume (e : Deduction) (p : ColourPath) : Option ColourPath :=
  match p with
  | []      => if e.COLOUR = 0 then some [] else none
  | o :: p' => if e.COLOUR = o then some p' else none


def leadsTo (d : Graph) : Nat → Vertex → ColourPath → Vertex → Bool
  | 0,        _, _, _ => false
  | fuel + 1, v, p, w =>
      if v = w then p.isEmpty
      else
        match edgeOfColour d v (p.headD 0) with
        | none   => false
        | some e => leadsTo d fuel e.END p.tail w

/-- (major, minor) vertex pairs at `v`: minor `ψ`, major `ψ ⊃ l(v)`. -/
def elimPairsAt (d : Graph) (v : Vertex) : List (Vertex × Vertex) :=
  let ps := predsOf d v
  ps.flatMap (fun major =>
    ps.filterMap (fun minor =>
      if major.FORMULA = Formula.implication minor.FORMULA v.FORMULA
      then some (major, minor) else none))

/-- Whether `u` already participates in an implication-elimination occurrence at `v`. -/
def elimPremiseAtB (d : Graph) (v u : Vertex) : Bool :=
  (elimPairsAt d v).any fun (major, minor) => major == u || minor == u

def mixedIntroPairs (d : Graph) (v : Vertex)
    (premiseFlow : Vertex → List _root_.DLDS.Flow.Routes.Route) : List _root_.DLDS.Flow.Routes.Route :=
  match v.FORMULA with
  | Formula.implication alpha beta =>
      (predsOf d v).flatMap fun premise =>
        if !elimPremiseAtB d v premise && premise.FORMULA == beta then
          (premiseFlow premise).flatMap fun (b, p) =>
            (edgesBetween d premise v).filterMap fun edge =>
              (consume edge p).map fun q => (depRemove b alpha, q)
        else []
  | _ => []

def uniqueRoot? (d : Graph) : Option Vertex :=
  match d.NODES.filter fun v => (Graph.neighborhood.outgoing v d).isEmpty with
  | [root] => some root
  | _ => none

def depSimilarB (left right : Dep) : Bool :=
  depSetEq left right || left.isEmpty || right.isEmpty

def reseedPremiseAgreesB (route : _root_.DLDS.Flow.Routes.Route) (edge : Deduction) : Bool :=
  (consume edge route.2).isSome

def reseedZeroPremiseB (route : _root_.DLDS.Flow.Routes.Route) (edge : Deduction) : Bool :=
  edge.COLOUR == 0 && (consume edge route.2).isSome

def rootSeedEligibleWithPreB (d : Graph) (root : Vertex)
    (rootPre : List Vertex) (v : Vertex) (ancestor : Ancestral) : Bool :=
  match ancestor.COLOURS with
  | head :: _ =>
      d.NODES.contains ancestor.START &&
      rootPre.contains ancestor.START &&
      leadsTo d (d.NODES.length + 1) v ancestor.COLOURS ancestor.START &&
      (Graph.neighborhood.outgoing v d).any fun edge =>
        edge.COLOUR == head &&
          (rootPre.contains edge.END || edge.END == root)
  | [] => false

def eligibleAncestorsAtRoot (d : Graph) (v : Vertex) : List Ancestral :=
  match uniqueRoot? d with
  | none => []
  | some root =>
      let rootPre := Pre d root
      (ancestorsInto d v).filter (rootSeedEligibleWithPreB d root rootPre v)


def elimReseedPairs (d : Graph) (v : Vertex)
    (premiseFlow : Vertex → List _root_.DLDS.Flow.Routes.Route) (ancestors : List Ancestral) :
    List _root_.DLDS.Flow.Routes.Route :=
  (elimPairsAt d v).flatMap fun (major, minor) =>
    (premiseFlow minor).flatMap fun minorRoute =>
      (premiseFlow major).flatMap fun majorRoute =>
        (edgesBetween d minor v).flatMap fun minorEdge =>
          (edgesBetween d major v).flatMap fun majorEdge =>
            if reseedPremiseAgreesB minorRoute minorEdge &&
                reseedPremiseAgreesB majorRoute majorEdge &&
                depSimilarB minorRoute.1 minorEdge.DEPENDENCY &&
                depSimilarB majorRoute.1 majorEdge.DEPENDENCY then
              ancestors.map fun ancestor =>
                (mergeDependencies minorRoute.1 majorRoute.1, ancestor.COLOURS)
            else []

def introReseedPairs (d : Graph) (v : Vertex)
    (premiseFlow : Vertex → List _root_.DLDS.Flow.Routes.Route) (ancestors : List Ancestral) :
    List _root_.DLDS.Flow.Routes.Route :=
  match predsOf d v, v.FORMULA with
  | [premise], Formula.implication alpha beta =>
      if premise.FORMULA == beta then
        (premiseFlow premise).flatMap fun route =>
          (edgesBetween d premise v).flatMap fun edge =>
            if reseedZeroPremiseB route edge &&
                depSimilarB route.1 edge.DEPENDENCY then
              ancestors.map fun ancestor =>
                (depRemove route.1 alpha, ancestor.COLOURS)
            else []
      else []
  | _, _ => []

/-- Interior reseeding clauses. Clause 8 uses per-premise residual/edge-colour
agreement; clause 7 retains its printed zero-premise condition. Both return
the recorded relative ancestral segment, subject to the scope guards above. -/
def reseedPairs (d : Graph) (v : Vertex)
    (premiseFlow : Vertex → List _root_.DLDS.Flow.Routes.Route) : List _root_.DLDS.Flow.Routes.Route :=
  let ancestors := eligibleAncestorsAtRoot d v
  if ancestors.isEmpty then []
  else (elimReseedPairs d v premiseFlow ancestors ++
    introReseedPairs d v premiseFlow ancestors).eraseDups


/--
 All flow pairs at `v` (routes from top-nodes down to `v`, with the residual
    telling how each route continues BELOW `v`). Fuelled on levels.
-/
def flowAt (d : Graph) : Nat → Vertex → List _root_.DLDS.Flow.Routes.Route
  | 0, _ => []
  | fuel + 1, v =>
      let preds := predsOf d v
      if v.HYPOTHESIS || preds.isEmpty then
        let anc := ancestorsInto d v
        if anc.isEmpty then [(_root_.DLDS.Flow.normalizeDep [v.FORMULA], [])]
        else anc.map (fun a => (_root_.DLDS.Flow.normalizeDep [v.FORMULA], a.COLOURS))
      else
        let elim : List _root_.DLDS.Flow.Routes.Route :=
          (elimPairsAt d v).flatMap (fun (major, minor) =>
            (flowAt d fuel minor).flatMap (fun (b₁, p₁) =>
              (flowAt d fuel major).flatMap (fun (b₂, p₂) =>
                (edgesBetween d minor v).flatMap (fun e₁ =>
                  (edgesBetween d major v).filterMap (fun e₂ =>
                    match consume e₁ p₁, consume e₂ p₂ with
                    | some q₁, some q₂ =>
                        if q₁ = q₂ then some (mergeDependencies b₁ b₂, q₁) else none
                    | _, _ => none)))))
        let intro : List _root_.DLDS.Flow.Routes.Route :=
          match preds, v.FORMULA with
          | [u], Formula.implication α β =>
              if u.FORMULA = β then
                (flowAt d fuel u).flatMap (fun (b, p) =>
                  (edgesBetween d u v).filterMap (fun e =>
                    (consume e p).map (fun q => (depRemove b α, q))))
              else []
          | _, _ => []
        let core := if (elimPairsAt d v).isEmpty then intro
          else elim ++ mixedIntroPairs d v (flowAt d fuel)
        (core ++ reseedPairs d v (flowAt d fuel)).eraseDups



/-- Rows of routes: a list of pairs of a vertex and its routes. -/
abbrev _root_.DLDS.Flow.Routes.Rows := List (Vertex × List _root_.DLDS.Flow.Routes.Route)

def _root_.DLDS.Flow.Routes.Rows.lookup? (productionList : _root_.DLDS.Flow.Routes.Rows) (v : Vertex) : Option (List _root_.DLDS.Flow.Routes.Route) :=
  (productionList.find? fun entry => entry.1 == v).map (fun entry => entry.2)


end DLDS.Flow.Routes

end
section


namespace DLDS.Flow.Routes

/-- The number of iterations used to compute rows: one more than the number of vertices. -/
def stdFuel (d : Graph) : Nat := d.NODES.length + 1


end DLDS.Flow.Routes

end
