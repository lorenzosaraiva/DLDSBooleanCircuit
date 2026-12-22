import DLDS.Flow.Grid.RouteCorrespondence

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.FlowBranchingGridBridge

namespace DLDS.Flow.ProductionFlow

/-- One premise of a rule application: the premise, the colour of the deduction edge that is used, and the dependency label of that edge. -/
structure Use (ι : Type) where
  port : ι
  colour : Nat := 0
  label : Dep := []

/-- How a route starts or restarts at a rule application: `plain` with the empty path, or `addressed start word` with the path `word` of an ancestor edge from `start`. -/
inductive Seed (ι : Type) where
  | plain
  | addressed (start : ι) (word : ColourPath)

def Seed.word : Seed ι → ColourPath
  | .plain => []
  | .addressed _ word => word

/-- A rule application: a hypothesis with its seeds; an introduction that discharges a formula from one premise; or an elimination with a major and a minor premise. Introductions and eliminations may carry seeds, which restart the path. -/
inductive Rule (ι : Type) where
  | hyp (uses : List (Seed ι))
  | intro (discharge : Formula) (premise : Use ι) (reseed : List (Seed ι) := [])
  | elim (major minor : Use ι) (reseed : List (Seed ι) := [])

/-- A formula and a rule application for each port. -/
structure Spec (ι : Type) where
  formula : ι → Formula
  rule : ι → Rule ι

/-- The formulas fit the rules: an introduction of `a` from `u` concludes `a ⊃ u`, and the major premise of an elimination is `minor ⊃ conclusion`. -/
def WellTyped (s : Spec ι) : Prop := ∀ p, match s.rule p with
  | .hyp _ => True
  | .intro a u _ => s.formula p = a >> s.formula u.port
  | .elim major minor _ => s.formula major.port = s.formula minor.port >> s.formula p

def Rule.inputs : Rule ι → List (Use ι)
  | .hyp _ => []
  | .intro _ u _ => [u]
  | .elim major minor _ => [major, minor]

def Rule.seeds : Rule ι → List (Seed ι)
  | .hyp seeds | .intro _ _ seeds | .elim _ _ seeds => seeds

def Use.edge (loc : ι → Vertex) (target : ι) (use : Use ι) : Deduction :=
  Deduction.edge (loc use.port) (loc target) use.colour use.label

structure Realizes (s : Spec ι) (loc : ι → Vertex) (d : Graph) : Prop where
  typed : WellTyped s
  formula : ∀ p, (loc p).FORMULA = s.formula p
  nodes : ∀ p, loc p ∈ d.NODES
  uses : ∀ p u, u ∈ (s.rule p).inputs → u.edge loc p ∈ d.EDGES


/-- A route crosses a use when the label of the use is empty or equals the dependencies of the route, and the colour of the use is consumed from its path. The result is the rest of the path. -/
def cross (u : Use ι) (r : _root_.DLDS.Flow.Routes.Route) : Option ColourPath :=
  if u.label.isEmpty || depSetEq r.1 u.label then
    consume (edge (node 0 0 (#"") false false []) (node 0 0 (#"") false false [])
      u.colour u.label) r.2
  else none

/-- The paths with which a route leaves a rule application: the rest of its path and, when every premise was used with colour 0 and the path is exhausted, the path of each seed. -/
def continuations (zeroInputs : Bool) (tail : ColourPath) (seeds : List (Seed ι)) :
    List ColourPath :=
  tail :: (if zeroInputs && tail.isEmpty then seeds.map Seed.word else [])

/-- The routes of one rule application, from the routes of its premises. A hypothesis creates one route per seed. An introduction removes the discharged formula. An elimination combines a route of the major premise with a route of the minor premise when the rests of their paths are equal, and unites their dependencies. -/
def step (s : Spec ι) (prior : ι → List _root_.DLDS.Flow.Routes.Route) (p : ι) : List _root_.DLDS.Flow.Routes.Route :=
  match s.rule p with
  | .hyp seeds => seeds.map fun seed => (_root_.DLDS.Flow.normalizeDep [s.formula p], seed.word)
  | .intro a u seeds => (prior u.port).flatMap fun r =>
      match cross u r with
      | none => []
      | some tail => (continuations (u.colour == 0) tail seeds).map
          fun word => (depRemove r.1 a, word)
  | .elim major minor seeds => (prior major.port).flatMap fun rMajor =>
      (prior minor.port).flatMap fun rMinor =>
      match cross major rMajor, cross minor rMinor with
      | some left, some right =>
          if left == right then
            (continuations (major.colour == 0 && minor.colour == 0) left seeds).map
              fun word => (mergeDependencies rMinor.1 rMajor.1, word)
          else []
      | _, _ => []

def evaluate (s : Spec ι) : Nat → ι → List _root_.DLDS.Flow.Routes.Route
  | 0, _ => []
  | n+1, p => step s (evaluate s n) p


def RouteND (s : Spec ι) (p : ι) (r : _root_.DLDS.Flow.Routes.Route) : Prop :=
  ∃ t : DLDS.NaturalDeduction.Tree, t.wellFormedB = true ∧ t.conclusion = s.formula p ∧
    _root_.DLDS.Flow.normalizeDep t.dependencies = r.1

theorem step_sound (s : Spec ι) (typed : WellTyped s)
    (prior : ι → List _root_.DLDS.Flow.Routes.Route) (ih : ∀ p r, r ∈ prior p → RouteND s p r) :
    ∀ p r, r ∈ step s prior p → RouteND s p r := by
  intro p r member
  have shape := typed p
  unfold step at member
  cases h : s.rule p with
  | hyp seeds =>
      simp only [h, List.mem_map] at member
      obtain ⟨seed, _, rfl⟩ := member
      exact ⟨.hyp (s.formula p), rfl, rfl, rfl⟩
  | intro a u seeds =>
      simp only [h, List.mem_flatMap] at member
      obtain ⟨input, hi, produced⟩ := member
      cases hc : cross u input with
      | none => simp [hc] at produced
      | some tail =>
          simp only [hc, List.mem_map] at produced
          obtain ⟨word, _, rfl⟩ := produced
          obtain ⟨tree, wf, conclusion, dependency⟩ := ih u.port input hi
          have shape : s.formula p = a >> s.formula u.port := by simpa [h] using shape
          refine ⟨.intro a (s.formula u.port) tree, ?_, shape.symm, ?_⟩
          · simp [DLDS.NaturalDeduction.Tree.wellFormedB, wf, conclusion]
          · rw [normalize_dependencies_intro, dependency]
  | elim major minor seeds =>
      simp only [h, List.mem_flatMap] at member
      obtain ⟨rMajor, hm, rMinor, hn, produced⟩ := member
      cases hl : cross major rMajor <;> cases hr : cross minor rMinor <;>
        simp only [hl, hr] at produced
      all_goals try contradiction
      split at produced
      · obtain ⟨word, _, rfl⟩ := List.mem_map.mp produced
        obtain ⟨tm, wm, cm, dm⟩ := ih major.port rMajor hm
        obtain ⟨tn, wn, cn, dn⟩ := ih minor.port rMinor hn
        have shape : s.formula major.port = s.formula minor.port >> s.formula p := by
          simpa [h] using shape
        refine ⟨.elim (s.formula minor.port) (s.formula p) tm tn, ?_, rfl, ?_⟩
        · simp [DLDS.NaturalDeduction.Tree.wellFormedB, wm, wn, cm, cn, shape]
        · rw [normalize_dependencies_elim, dm, dn]
      · contradiction


def Use.map (f : ι → κ) (u : Use ι) : Use κ := ⟨f u.port, u.colour, u.label⟩
def Seed.map (f : ι → κ) : Seed ι → Seed κ
  | .plain => .plain
  | .addressed p w => .addressed (f p) w
def Rule.map (f : ι → κ) : Rule ι → Rule κ
  | .hyp seeds => .hyp (seeds.map (Seed.map f))
  | .intro a u seeds => .intro a (u.map f) (seeds.map (Seed.map f))
  | .elim u v seeds => .elim (u.map f) (v.map f) (seeds.map (Seed.map f))

@[simp] theorem seed_word_map (f : ι → κ) (seed : Seed ι) :
    (seed.map f).word = seed.word := by cases seed <;> rfl

@[simp] theorem inputs_map (f : ι → κ) (rule : Rule ι) :
    (rule.map f).inputs = rule.inputs.map (Use.map f) := by cases rule <;> rfl

@[simp] theorem seeds_map (f : ι → κ) (rule : Rule ι) :
    (rule.map f).seeds = rule.seeds.map (Seed.map f) := by cases rule <;> rfl

@[simp] theorem edge_map (f : ι → κ) (loc : ι → Vertex) (loc' : κ → Vertex)
    (h : ∀ p, loc' (f p) = loc p) (u : Use ι) (p : ι) :
    (u.map f).edge loc' (f p) = u.edge loc p := by simp [Use.map, Use.edge, h]

theorem evaluate_embedding (s : Spec ι) (t : Spec κ) (f : ι → κ)
    (forms : ∀ p, t.formula (f p) = s.formula p)
    (rules : ∀ p, t.rule (f p) = (s.rule p).map f) :
    ∀ n p, evaluate t n (f p) = evaluate s n p := by
  intro n
  induction n with
  | zero => intro p; rfl
  | succ n ih =>
      intro p
      simp only [evaluate, step, rules]
      cases h : s.rule p <;>
        simp [Rule.map, Use.map, forms, cross, continuations,
          List.map_map, Function.comp_def, ih]

end DLDS.Flow.ProductionFlow
