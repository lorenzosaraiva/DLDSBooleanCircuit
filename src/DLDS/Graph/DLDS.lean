import DLDS.Flow.Grid.TokenRouting


open scoped Classical

namespace DLDS.Flow.Semantic

 

/-- Extract the list of unique formulas from a DLDS. This forms the "column universe" for the circuit grid. -/
def buildFormulas (d : Graph) : List Formula :=
  (d.NODES.map (·.FORMULA)).eraseDups


/-- Generate encoder vector for an implication introduction rule. For A⊃B, creates a vector with bit i = true iff formulas[i] = A. This encodes which assumption gets discharged. -/
def encoderForIntro (formulas : List Formula) (φ : Formula)
    : Option (List.Vector Bool formulas.length) :=
  match φ with
  | .implication A _ =>
      some ⟨formulas.map (fun ψ => decide (ψ = A)), by rw [List.length_map]⟩
  | _ => none


/-- Lists the input columns and edge identifiers for each rule concluding the formula. Introduction reads its consequent, elimination reads matching implications and their antecedents, and repetition reads the formula itself. -/
def buildIncomingMapForFormula
    (formulas : List Formula)
    (formula : Formula) : NodeIncoming :=
  let introMap := match formula with
    | .implication _ B =>
        let b_idx := formulas.idxOf B
        [[(b_idx, 0)]]
    | _ => []
  let elimMaps := formulas.zipIdx.filterMap fun (f, idx) =>
    match f with
    | .implication A B =>
        if B = formula then
          let a_idx := formulas.idxOf A
          some [(idx, 0), (a_idx, 0)]
        else none
    | _ => none
  let self_idx := formulas.idxOf formula
  let repMap := [[(self_idx, 0)]]
  introMap ++ elimMaps ++ repMap

/-- Build complete incoming map for all formulas. -/
def buildIncomingMap (formulas : List Formula) : LayerIncoming :=
  formulas.map (buildIncomingMapForFormula formulas)


lemma nodeForFormula_nodupIds (formulas : List Formula) (formula : Formula) :
    let introData := match formula with
      | .implication _ _ => match encoderForIntro formulas formula with
        | some encoder => [encoder]
        | none => []
      | _ => []
    let elimData := formulas.zipIdx.filterMap fun (f, idx) =>
      match f with
      | .implication _ B => if B = formula then some idx else none
      | _ => none
    let introRules := introData.zipIdx.map fun (encoder, pos) =>
      mkIntroRule pos encoder false
    let elimRules := elimData.zipIdx.map fun (_, pos) =>
      mkElimRule (introData.length + pos) false false
    let repRules := [mkRepetitionRule (introData.length + elimData.length) false]
    ((introRules ++ elimRules ++ repRules).map (fun (r : Rule formulas.length) => r.ruleId)).Nodup := by
  intro introData elimData introRules elimRules repRules
  rw [List.nodup_iff_injective_get]
  intro ⟨i, hi⟩ ⟨j, hj⟩ heq
  ext
  have id_eq_pos : ∀ k (hk : k < (introRules ++ elimRules ++ repRules).length),
      (introRules ++ elimRules ++ repRules)[k].ruleId = k := by
    intro k hk
    simp only [introRules, elimRules, repRules] at hk ⊢
    simp only [List.length_append, List.length_map, List.length_zipIdx, List.length_singleton] at hk
    simp only [List.getElem_append]
    split_ifs with h1 h2
    ·
      simp only [List.getElem_map, List.getElem_zipIdx, mkIntroRule]
      omega
    ·
      simp only [List.getElem_map, List.getElem_zipIdx, mkElimRule]
      simp only [List.length_map, List.length_zipIdx] at h1 h2 ⊢
      have hle : introData.length ≤ k := Nat.not_lt.mp h2
      omega
    ·
      simp only at h1
      simp only [List.getElem_singleton, mkRepetitionRule]
      simp only [List.length_map, List.length_zipIdx, List.length_append] at h1 hk
      have hk_eq : k = introData.length + elimData.length := by omega
      subst hk_eq
      simp only
  simp only [List.get_eq_getElem, List.getElem_map] at heq
  have hi' : i < (introRules ++ elimRules ++ repRules).length := by
    simp only [List.length_map] at hi; exact hi
  have hj' : j < (introRules ++ elimRules ++ repRules).length := by
    simp only [List.length_map] at hj; exact hj
  rw [id_eq_pos i hi', id_eq_pos j hj'] at heq
  exact heq

/-- Construct a circuit node for a formula. Creates rules with sequential IDs: - INTRO (id=0): If formula is A⊃B, discharge assumption A - ELIM (id=1,2,...): For each A⊃formula in the universe - REP (id=last): Identity/structural rule. -/

def nodeForFormula (formulas : List Formula) (formula : Formula)
  : CircuitNode formulas.length :=

  let introData := match formula with
    | .implication _ _ =>
        match encoderForIntro formulas formula with
        | some encoder => [encoder]
        | none => []
    | _ => []

  let elimData := formulas.zipIdx.filterMap fun (f, idx) =>
    match f with
    | .implication _ B =>
        if B = formula then some idx
        else none
    | _ => none

  let introRules := introData.zipIdx.map fun (encoder, pos) =>
    mkIntroRule pos encoder false

  let elimRules := elimData.zipIdx.map fun (_, pos) =>
    mkElimRule (introData.length + pos) false false

  let repRules := [mkRepetitionRule (introData.length + elimData.length) false]

  let rules := introRules ++ elimRules ++ repRules

  { rules := rules
    nodupIds := nodeForFormula_nodupIds formulas formula
  }


/-- Boolean encoding of a DLDS dependency set as the dependency bitstring `b⃗`; bit `i` is true exactly when `formulas[i]` is listed. -/
def depVector (formulas : List Formula) (deps : List Formula) :
    List.Vector Bool formulas.length :=
  ⟨formulas.map (fun φ => decide (φ ∈ deps)), by simp⟩

lemma depVector_get (formulas deps : List Formula) (i : Fin formulas.length) :
    (depVector formulas deps).get i = decide (formulas.get i ∈ deps) := by
  rcases i with ⟨i, hi⟩
  simp [depVector, List.Vector.get]

lemma depVector_nil_get (formulas : List Formula) (i : Fin formulas.length) :
    (depVector formulas []).get i = false := by
  simp [depVector_get]

lemma depVector_nil_eq_replicate (formulas : List Formula) :
    depVector formulas [] = List.Vector.replicate formulas.length false := by
  apply List.Vector.ext
  intro i
  simp [depVector_nil_get, List.Vector.get_replicate]


/-- Consequent of an implication, else `none`. Used to match the ⊃I premise. -/
def consequent? : Formula → Option Formula
  | Formula.implication _ β => some β
  | _                       => none

/-- Antecedent of an implication, else `none`. The assumption discharged by ⊃I. -/
def antecedent? : Formula → Option Formula
  | Formula.implication α _ => some α
  | _                       => none

/-- Shared classifier for the natural-deduction rule applied at a DLDS node. -/
inductive DLDSRuleClass where
  | hypothesis
  | intro (premise : Deduction)
  | elim (major minor : Deduction)
  deriving Repr

def classifyRule? (v : Vertex) (d : Graph) : Option DLDSRuleClass :=
  let inc := Graph.neighborhood.incoming v d
  if v.HYPOTHESIS = true then
    some DLDSRuleClass.hypothesis
  else
    match inc with
    | [p] =>
        if consequent? v.FORMULA = some p.START.FORMULA then
          some (DLDSRuleClass.intro p)
        else
          none
    | [e₁, e₂] =>
        if e₁.START.FORMULA = Formula.implication e₂.START.FORMULA v.FORMULA then
          some (DLDSRuleClass.elim e₁ e₂)
        else if e₂.START.FORMULA = Formula.implication e₁.START.FORMULA v.FORMULA then
          some (DLDSRuleClass.elim e₂ e₁)
        else
          none
    | _ => none


lemma mem_incoming_loop_mem_edges (v : Vertex) {e : Deduction} :
    ∀ edges : List Deduction,
      e ∈ Graph.neighborhood.incoming.loop v edges → e ∈ edges
  | [], he => by
      rw [Graph.neighborhood.incoming.loop.eq_1] at he
      simp at he
  | ed :: edges, he => by
      rw [Graph.neighborhood.incoming.loop.eq_2] at he
      by_cases hend : ed.END = v
      · simp [hend] at he
        exact he.elim (fun h => by subst h; exact List.Mem.head edges)
          (fun h => List.mem_cons_of_mem ed
            (mem_incoming_loop_mem_edges v edges h))
      · simp [hend] at he
        exact List.mem_cons_of_mem ed
          (mem_incoming_loop_mem_edges v edges he)

lemma mem_incoming_loop_end_eq (v : Vertex) {e : Deduction} :
    ∀ edges : List Deduction,
      e ∈ Graph.neighborhood.incoming.loop v edges → e.END = v
  | [], he => by
      rw [Graph.neighborhood.incoming.loop.eq_1] at he
      simp at he
  | ed :: edges, he => by
      rw [Graph.neighborhood.incoming.loop.eq_2] at he
      by_cases hend : ed.END = v
      · simp [hend] at he
        exact he.elim (fun h => by subst h; exact hend)
          (fun h => mem_incoming_loop_end_eq v edges h)
      · simp [hend] at he
        exact mem_incoming_loop_end_eq v edges he

lemma mem_incoming_mem_edges (v : Vertex) (d : Graph) {e : Deduction}
    (he : e ∈ Graph.neighborhood.incoming v d) : e ∈ d.EDGES := by
  rw [Graph.neighborhood.incoming.eq_1] at he
  exact mem_incoming_loop_mem_edges v d.EDGES he

lemma mem_incoming_end_eq (v : Vertex) (d : Graph) {e : Deduction}
    (he : e ∈ Graph.neighborhood.incoming v d) : e.END = v := by
  rw [Graph.neighborhood.incoming.eq_1] at he
  exact mem_incoming_loop_end_eq v d.EDGES he

lemma mem_incoming_loop_of_mem_edges_end_eq (v : Vertex) {e : Deduction} :
    ∀ edges : List Deduction,
      e ∈ edges → e.END = v → e ∈ Graph.neighborhood.incoming.loop v edges
  | [], hmem, _ => by simp at hmem
  | ed :: edges, hmem, hend => by
      rw [Graph.neighborhood.incoming.loop.eq_2]
      by_cases heq : ed.END = v
      · simp [heq]
        cases hmem with
        | head =>
            simp
        | tail _ htail =>
            exact Or.inr (mem_incoming_loop_of_mem_edges_end_eq v edges htail hend)
      · simp [heq]
        cases hmem with
        | head =>
            exact False.elim (heq hend)
        | tail _ htail =>
            exact mem_incoming_loop_of_mem_edges_end_eq v edges htail hend

lemma mem_incoming_of_mem_edges_end_eq (v : Vertex) (d : Graph) {e : Deduction}
    (hedge : e ∈ d.EDGES) (hend : e.END = v) :
    e ∈ Graph.neighborhood.incoming v d := by
  rw [Graph.neighborhood.incoming.eq_1]
  exact mem_incoming_loop_of_mem_edges_end_eq v d.EDGES hedge hend

lemma mem_outgoing_loop_mem_edges (v : Vertex) {e : Deduction} :
    ∀ edges : List Deduction,
      e ∈ Graph.neighborhood.outgoing.loop v edges → e ∈ edges
  | [], he => by
      rw [Graph.neighborhood.outgoing.loop.eq_1] at he
      simp at he
  | ed :: edges, he => by
      rw [Graph.neighborhood.outgoing.loop.eq_2] at he
      by_cases hstart : ed.START = v
      · simp [hstart] at he
        exact he.elim (fun h => by subst h; exact List.Mem.head edges)
          (fun h => List.mem_cons_of_mem ed
            (mem_outgoing_loop_mem_edges v edges h))
      · simp [hstart] at he
        exact List.mem_cons_of_mem ed
          (mem_outgoing_loop_mem_edges v edges he)

lemma mem_outgoing_loop_start_eq (v : Vertex) {e : Deduction} :
    ∀ edges : List Deduction,
      e ∈ Graph.neighborhood.outgoing.loop v edges → e.START = v
  | [], he => by
      rw [Graph.neighborhood.outgoing.loop.eq_1] at he
      simp at he
  | ed :: edges, he => by
      rw [Graph.neighborhood.outgoing.loop.eq_2] at he
      by_cases hstart : ed.START = v
      · simp [hstart] at he
        exact he.elim (fun h => by subst h; exact hstart)
          (fun h => mem_outgoing_loop_start_eq v edges h)
      · simp [hstart] at he
        exact mem_outgoing_loop_start_eq v edges he

lemma mem_outgoing_mem_edges (v : Vertex) (d : Graph) {e : Deduction}
    (he : e ∈ Graph.neighborhood.outgoing v d) : e ∈ d.EDGES := by
  rw [Graph.neighborhood.outgoing.eq_1] at he
  exact mem_outgoing_loop_mem_edges v d.EDGES he

lemma mem_outgoing_start_eq (v : Vertex) (d : Graph) {e : Deduction}
    (he : e ∈ Graph.neighborhood.outgoing v d) : e.START = v := by
  rw [Graph.neighborhood.outgoing.eq_1] at he
  exact mem_outgoing_loop_start_eq v d.EDGES he

lemma mem_outgoing_loop_of_mem_edges_start_eq (v : Vertex) {e : Deduction} :
    ∀ edges : List Deduction,
      e ∈ edges → e.START = v → e ∈ Graph.neighborhood.outgoing.loop v edges
  | [], hmem, _ => by simp at hmem
  | ed :: edges, hmem, hstart => by
      rw [Graph.neighborhood.outgoing.loop.eq_2]
      by_cases heq : ed.START = v
      · simp [heq]
        cases hmem with
        | head =>
            simp
        | tail _ htail =>
            exact Or.inr (mem_outgoing_loop_of_mem_edges_start_eq v edges htail hstart)
      · simp [heq]
        cases hmem with
        | head =>
            exact False.elim (heq hstart)
        | tail _ htail =>
            exact mem_outgoing_loop_of_mem_edges_start_eq v edges htail hstart

lemma mem_outgoing_of_mem_edges_start_eq (v : Vertex) (d : Graph) {e : Deduction}
    (hedge : e ∈ d.EDGES) (hstart : e.START = v) :
    e ∈ Graph.neighborhood.outgoing v d := by
  rw [Graph.neighborhood.outgoing.eq_1]
  exact mem_outgoing_loop_of_mem_edges_start_eq v d.EDGES hedge hstart


lemma classifyRule?_intro_formula_implication {d : Graph} {v : Vertex} {p : Deduction}
    (hclass : classifyRule? v d = some (DLDSRuleClass.intro p)) :
    ∃ A B, v.FORMULA = Formula.implication A B := by
  unfold classifyRule? at hclass
  by_cases hhyp : v.HYPOTHESIS = true
  · simp [hhyp] at hclass
  · simp [hhyp] at hclass
    cases hinc : Graph.neighborhood.incoming v d with
    | nil => simp [hinc] at hclass
    | cons e es =>
        cases es with
        | nil =>
            simp [hinc] at hclass
            obtain ⟨hcons, _⟩ := hclass
            cases hform : v.FORMULA with
            | atom name =>
                rw [hform] at hcons
                simp [consequent?] at hcons
            | implication A B => exact ⟨A, B, rfl⟩
        | cons e2 es2 =>
            cases es2 with
            | nil =>
                simp [hinc] at hclass
                split at hclass <;> simp at hclass
            | cons e3 es3 =>
                simp [hinc] at hclass

lemma classifyRule?_elim_major_mem_incoming {d : Graph} {v : Vertex}
    {major minor : Deduction}
    (hclass : classifyRule? v d = some (DLDSRuleClass.elim major minor)) :
    major ∈ Graph.neighborhood.incoming v d ∧
      ∃ A, major.START.FORMULA = Formula.implication A v.FORMULA := by
  unfold classifyRule? at hclass
  by_cases hhyp : v.HYPOTHESIS = true
  · simp [hhyp] at hclass
  · simp [hhyp] at hclass
    cases hinc : Graph.neighborhood.incoming v d with
    | nil => simp [hinc] at hclass
    | cons e es =>
        cases es with
        | nil => simp [hinc] at hclass
        | cons e2 es2 =>
            cases es2 with
            | nil =>
                simp [hinc] at hclass
                by_cases h12 : e.START.FORMULA = Formula.implication e2.START.FORMULA v.FORMULA
                · simp [h12] at hclass
                  obtain ⟨hmajor, _⟩ := hclass
                  have hmem : major ∈ [e, e2] := by
                    simp [← hmajor]
                  have hshape : major.START.FORMULA =
                      Formula.implication e2.START.FORMULA v.FORMULA := by
                    simpa [← hmajor] using h12
                  exact ⟨hmem, ⟨e2.START.FORMULA, hshape⟩⟩
                · simp [h12] at hclass
                  by_cases h21 : e2.START.FORMULA = Formula.implication e.START.FORMULA v.FORMULA
                  · simp [h21] at hclass
                    obtain ⟨hmajor, _⟩ := hclass
                    have hmem : major ∈ [e, e2] := by
                      simp [← hmajor]
                    have hshape : major.START.FORMULA =
                        Formula.implication e.START.FORMULA v.FORMULA := by
                      simpa [← hmajor] using h21
                    exact ⟨hmem, ⟨e.START.FORMULA, hshape⟩⟩
                  · simp [h21] at hclass
            | cons e3 es3 =>
                simp [hinc] at hclass

lemma classifyRule?_elim_major_formula_eq_minor {d : Graph} {v : Vertex}
    {major minor : Deduction}
    (hclass : classifyRule? v d = some (DLDSRuleClass.elim major minor)) :
    major.START.FORMULA = Formula.implication minor.START.FORMULA v.FORMULA := by
  unfold classifyRule? at hclass
  by_cases hhyp : v.HYPOTHESIS = true
  · simp [hhyp] at hclass
  · simp [hhyp] at hclass
    cases hinc : Graph.neighborhood.incoming v d with
    | nil => simp [hinc] at hclass
    | cons e es =>
        cases es with
        | nil => simp [hinc] at hclass
        | cons e2 es2 =>
            cases es2 with
            | nil =>
                simp [hinc] at hclass
                by_cases h12 : e.START.FORMULA = Formula.implication e2.START.FORMULA v.FORMULA
                · simp [h12] at hclass
                  obtain ⟨hmajor, hminor⟩ := hclass
                  subst hmajor
                  subst hminor
                  exact h12
                · simp [h12] at hclass
                  by_cases h21 : e2.START.FORMULA = Formula.implication e.START.FORMULA v.FORMULA
                  · simp [h21] at hclass
                    obtain ⟨hmajor, hminor⟩ := hclass
                    subst hmajor
                    subst hminor
                    exact h21
                  · simp [h21] at hclass
            | cons e3 es3 =>
                simp [hinc] at hclass

lemma classifyRule?_intro_incoming_eq {d : Graph} {v : Vertex} {p e : Deduction}
    (hclass : classifyRule? v d = some (DLDSRuleClass.intro p))
    (he : e ∈ Graph.neighborhood.incoming v d) :
    e = p := by
  unfold classifyRule? at hclass
  by_cases hhyp : v.HYPOTHESIS = true
  · simp [hhyp] at hclass
  · simp [hhyp] at hclass
    cases hinc : Graph.neighborhood.incoming v d with
    | nil =>
        simp [hinc] at he
    | cons e1 es =>
        cases es with
        | nil =>
            simp [hinc] at hclass
            simp [hinc] at he
            obtain ⟨_, hp⟩ := hclass
            exact he.trans hp
        | cons e2 es2 =>
            cases es2 with
            | nil =>
                simp [hinc] at hclass
                split at hclass <;> simp at hclass
            | cons e3 es3 =>
                simp [hinc] at hclass


lemma classifyRule?_elim_incoming_eq_major_or_minor {d : Graph} {v : Vertex}
    {major minor e : Deduction}
    (hclass : classifyRule? v d = some (DLDSRuleClass.elim major minor))
    (he : e ∈ Graph.neighborhood.incoming v d) :
    e = major ∨ e = minor := by
  unfold classifyRule? at hclass
  by_cases hhyp : v.HYPOTHESIS = true
  · simp [hhyp] at hclass
  · simp [hhyp] at hclass
    cases hinc : Graph.neighborhood.incoming v d with
    | nil =>
        simp [hinc] at he
    | cons e1 es =>
        cases es with
        | nil =>
            simp [hinc] at hclass
        | cons e2 es2 =>
            cases es2 with
            | nil =>
                simp [hinc] at hclass
                simp [hinc] at he
                by_cases h12 :
                    e1.START.FORMULA =
                      Formula.implication e2.START.FORMULA v.FORMULA
                · simp [h12] at hclass
                  obtain ⟨hmajor, hminor⟩ := hclass
                  subst hmajor
                  subst hminor
                  cases he with
                  | inl he1 =>
                      left
                      exact he1
                  | inr he2 =>
                      right
                      exact he2
                · simp [h12] at hclass
                  by_cases h21 :
                      e2.START.FORMULA =
                        Formula.implication e1.START.FORMULA v.FORMULA
                  · simp [h21] at hclass
                    obtain ⟨hmajor, hminor⟩ := hclass
                    subst hmajor
                    subst hminor
                    cases he with
                    | inl he1 =>
                        right
                        exact he1
                    | inr he2 =>
                        left
                        exact he2
                  · simp [h21] at hclass
            | cons e3 es3 =>
                simp [hinc] at hclass






/-- One colour-`c` step: extend `reached` with the END of every colour-`c`
    deduction edge whose START is already reached. -/
def colour_one_step (EDGES : List Deduction) (c : Nat) (reached : List Vertex) : List Vertex :=
  EDGES.foldr
    (fun e acc => if (e.COLOUR = c) ∧ (e.START ∈ reached) then e.END :: acc else acc)
    reached

/-- Iterate `colour_one_step` `fuel` times to approximate the colour-`c`
    reachability closure of `reached`. -/
def colour_closure : Nat → List Deduction → Nat → List Vertex → List Vertex
  | 0,        _,     _, reached => reached
  | fuel + 1, EDGES, c, reached => colour_closure fuel EDGES c (colour_one_step EDGES c reached)

def colour_descendants (EDGES : List Deduction) (c : Nat) (v : Vertex) : List Vertex :=
  let seeds := EDGES.filterMap
    (fun e => if (e.COLOUR = c) ∧ (e.START = v) then some e.END else none)
  colour_closure EDGES.length EDGES c seeds

/-- **Color-Acyclicity**: for each colour, the colour-`i` deduction
    subgraph is acyclic. A cycle in colour `i` would make some edge's START
    reachable from itself through colour-`i` edges, so we forbid exactly that. -/
def ColorAcyclicity (d : Graph) : Prop :=
  ∀ e ∈ d.EDGES, e.START ∉ colour_descendants d.EDGES e.COLOUR e.START


/-- Each listed deduction goes from a vertex exactly one level higher than its target. -/
def _root_.DLDS.Flow.UnitLevels (d : Graph) : Prop :=
  ∀ e ∈ d.EDGES, e.START.LEVEL = e.END.LEVEL + 1

/-- **Simplicity**: at most one deduction edge per `(START, END, COLOUR)`. -/
def Simplicity (d : Graph) : Prop :=
  ∀ e₁ ∈ d.EDGES, ∀ e₂ ∈ d.EDGES,
    (e₁.START = e₂.START ∧ e₁.END = e₂.END ∧ e₁.COLOUR = e₂.COLOUR) → e₁ = e₂

def AncestorSimplicity (d : Graph) : Prop :=
  ∀ p₁ ∈ d.PATHS, ∀ p₂ ∈ d.PATHS,
    (p₁.START = p₂.START ∧ p₁.END = p₂.END ∧ p₁.COLOURS = p₂.COLOURS) → p₁ = p₂

/-- **Ancestor-Edges**: ancestral edges go upward in level. -/
def AncestorEdges (d : Graph) : Prop :=
  ∀ p ∈ d.PATHS, p.START.LEVEL < p.END.LEVEL


/-- Relative address lookup.

    Starting from `origin`, consume `γ` left-to-right. At each step, if the
    current node has a unique outgoing deduction edge, follow it. Otherwise,
    follow the unique outgoing edge whose colour is the current head of `γ`.
    If neither choice is unique, the address is invalid.

    The fuel is `d.NODES.length + 1`: a valid acyclic address cannot pass
    through more graph vertices than this, while the recursion also strictly
    consumes `γ` at each successful step. -/
def relativeAddress (d : Graph) (origin : Vertex) (γ : List Nat) : Option Vertex :=
  loop (d.NODES.length + 1) origin γ
where
  loop : Nat → Vertex → List Nat → Option Vertex
  | _, b, [] => some b
  | 0, _, _ :: _ => none
  | fuel + 1, b, colour :: rest =>
      match Graph.neighborhood.outgoing b d with
      | [g] => loop fuel g.END rest
      | outs =>
          match outs.filter (fun e => e.COLOUR = colour) with
          | [g] => loop fuel g.END rest
          | _ => none


def AncestorBackwayInformation (d : Graph) : Prop :=
  ∀ p ∈ d.PATHS, relativeAddress d p.END p.COLOURS = some p.START


/-- **Non-Nested-Ancestor-Edges**: no two ancestral intervals are
    properly nested by their endpoint levels. -/
def NonNestedAncestorEdges (d : Graph) : Prop :=
  ∀ p₁ ∈ d.PATHS, ∀ p₂ ∈ d.PATHS,
    ¬ (p₁.START.LEVEL < p₂.START.LEVEL ∧ p₂.END.LEVEL < p₁.END.LEVEL) ∧
    ¬ (p₂.START.LEVEL < p₁.START.LEVEL ∧ p₁.END.LEVEL < p₂.END.LEVEL)


def outDep (v : Vertex) (d : Graph) : List Formula :=
  match classifyRule? v d with
  | some DLDSRuleClass.hypothesis => _root_.DLDS.Flow.normalizeDep [v.FORMULA]
  | some (DLDSRuleClass.intro p) =>
      match antecedent? v.FORMULA with
      | some α => _root_.DLDS.Flow.normalizeDep (List.removeAll p.DEPENDENCY [α])
      | none   => _root_.DLDS.Flow.normalizeDep p.DEPENDENCY
  | some (DLDSRuleClass.elim major minor) =>
      _root_.DLDS.Flow.normalizeDep (minor.DEPENDENCY ++ major.DEPENDENCY)
  | none => _root_.DLDS.Flow.normalizeDep []

/-- Boolean shape test mirroring the `outDep` cases: hypothesis; one-premise ⊃I
    whose premise proves the consequent of `v.FORMULA`; two-premise ⊃E whose two
    premises are `ψ >> v.FORMULA` and `ψ` (matched by formula). -/
def ruleShapeOKB (v : Vertex) (d : Graph) : Bool :=
  (classifyRule? v d).isSome

/-- The natural-deduction rule shape at `v` is well-formed. -/
abbrev RuleShapeOK (v : Vertex) (d : Graph) : Prop := ruleShapeOKB v d = true


def LocalRuleCorrect (d : Graph) : Prop :=
  ∀ v ∈ d.NODES,
    (Graph.neighborhood.outgoing v d ≠ []) →
      RuleShapeOK v d ∧ (∀ e ∈ Graph.neighborhood.outgoing v d, e.DEPENDENCY = outDep v d)

/-- **closed-derivation.** Every root (`Graph.neighborhood.outgoing` empty) has a
    well-formed rule shape and the rule computed over its incoming edges emits
    the empty dependency, i.e. all assumptions are discharged. -/
def RootDischarged (d : Graph) : Prop :=
  ∀ r ∈ d.NODES, (Graph.neighborhood.outgoing r d = []) →
    RuleShapeOK r d ∧ outDep r d = []

/-- **Leaf/kernel partition.** Hypothesis nodes are leaves of the deduction
    graph: they may feed later rule applications through outgoing edges, but no
    deduction rule may feed into them. This closes the faithfulness gap where a
    node marked `HYPOTHESIS=true` was classified as a leaf while still receiving
    incoming carriers in the grid. -/
def HypothesesHaveNoIncoming (d : Graph) : Prop :=
  ∀ v ∈ d.NODES, v.HYPOTHESIS = true → Graph.neighborhood.incoming v d = []

/-- Graph validity combines hygiene, colouring, level, simplicity, rule and discharge checks. Conditions on ancestor paths hold vacuously on the simple-tree fragment, whose path list is empty. -/


structure ValidDLDS (d : Graph) : Prop where
  hygiene : _root_.DLDS.Flow.check_dlds d
  leveledColored : _root_.DLDS.Flow.UnitLevels d
  simplicity : Simplicity d
  ancestorSimplicity : AncestorSimplicity d
  hypNoIncoming : HypothesesHaveNoIncoming d
  localRuleCorrect : LocalRuleCorrect d
  rootDischarged : RootDischarged d
  colorAcyclicity : ColorAcyclicity d
  ancestorEdges : AncestorEdges d
  ancestorBackwayInformation : AncestorBackwayInformation d
  nonNestedAncestorEdges : NonNestedAncestorEdges d


end DLDS.Flow.Semantic
