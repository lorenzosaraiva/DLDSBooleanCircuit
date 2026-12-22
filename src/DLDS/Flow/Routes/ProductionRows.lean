import DLDS.Flow.Certificate.MultipleIntroductionKernel
import DLDS.Flow.Routes.Multiple.IntroductionLocality
import DLDS.Flow.Routes.ProductionFlow

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.ProductionRows

deriving instance DecidableEq for DLDS.Flow.ProductionFlow.Use
deriving instance DecidableEq for DLDS.Flow.ProductionFlow.Seed
deriving instance DecidableEq for DLDS.Flow.ProductionFlow.Rule

/-- A rule application whose premises are vertices. -/
abbrev Production := DLDS.Flow.ProductionFlow.Rule Vertex
/-- A table of rule applications: pairs of a vertex and a rule application at that vertex. -/
abbrev ProductionEntries := List (Vertex × Production)

def spec (production : Production) : Spec Vertex :=
  ⟨Vertex.FORMULA, fun _ => production⟩

/-- The formulas of the vertex and of the premises fit the rule; a hypothesis entry requires the vertex to be marked as a hypothesis. -/
def typedB (v : Vertex) : Production → Bool
  | .hyp _ => v.HYPOTHESIS
  | .intro a u _ => v.FORMULA == a >> u.port.FORMULA
  | .elim major minor _ => major.port.FORMULA == minor.port.FORMULA >> v.FORMULA

/-- An addressed seed must be an ancestor edge of the graph arriving at the vertex. -/
def seedBoundB (d : Graph) (v : Vertex) : Seed Vertex → Bool
  | .plain => true
  | .addressed start word => d.PATHS.contains (path start v word)

/-- An entry is admitted at a vertex when its formulas fit, every premise use is a deduction edge of the graph arriving at the vertex, and every addressed seed is an ancestor edge arriving at the vertex. -/
def authorizedB (d : Graph) (v : Vertex) (production : Production) : Bool :=
  typedB v production &&
    (production.inputs.all fun u => decide (u.edge id v ∈ Graph.neighborhood.incoming v d)) &&
    (production.seeds.all (seedBoundB d v))

/-- The routes of one entry at a vertex, or none when the entry is not admitted. -/
def contribution (d : Graph) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex)
    (production : Production) : List _root_.DLDS.Flow.Routes.Route :=
  if authorizedB d v production then DLDS.Flow.ProductionFlow.step (spec production) prior v else []

/-- The routes of a vertex: those of all the entries of the table at that vertex, without repetition. -/
def step (productionList : ProductionEntries) (d : Graph) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex) : List _root_.DLDS.Flow.Routes.Route :=
  (productionList.flatMap fun (atVertex, production) =>
    if atVertex == v then contribution d prior v production else []).eraseDups

theorem contribution_congr (d : Graph) (v : Vertex) (production : Production)
    (left right : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (agree : ∀ u ∈ predsOf d v, left u = right u) :
    contribution d left v production = contribution d right v production := by
  unfold contribution
  split
  · rename_i permitted
    have inputs : ∀ u ∈ production.inputs, left u.port = right u.port := by
      intro u member
      have parts : (typedB v production = true ∧
          (production.inputs.all fun u => decide (u.edge id v ∈ Graph.neighborhood.incoming v d)) = true) ∧
          (production.seeds.all (seedBoundB d v)) = true := by
        simpa only [authorizedB, Bool.and_eq_true] using permitted
      have checks := parts.1.2
      have present : u.edge id v ∈ Graph.neighborhood.incoming v d :=
        of_decide_eq_true (List.all_eq_true.mp checks u member)
      exact agree u.port (DLDS.Flow.OnGraph.incoming_start_pred d v _ present)
    cases production with
    | hyp seeds => rfl
    | intro a u seeds =>
        have h := inputs u (by simp [Rule.inputs])
        simp only [DLDS.Flow.ProductionFlow.step, spec, h]
    | elim major minor seeds =>
        have hm := inputs major (by simp [Rule.inputs])
        have hn := inputs minor (by simp [Rule.inputs])
        simp only [DLDS.Flow.ProductionFlow.step, spec, hm, hn]
  · rfl

theorem step_congr (productionList : ProductionEntries) (d : Graph) (v : Vertex)
    (left right : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (agree : ∀ u ∈ predsOf d v, left u = right u) :
    step productionList d left v = step productionList d right v := by
  unfold step
  congr 1
  apply List.flatMap_congr
  rintro ⟨atVertex, production⟩ _
  dsimp only
  split
  · exact contribution_congr d v production left right agree
  · rfl

/-- The step of a table, with the proof that it reads only the rows of the premises. -/
def kernel (productionList : ProductionEntries) : _root_.DLDS.Flow.Kernel :=
  ⟨step productionList, step_congr productionList⟩

abbrev evaluate (productionList : ProductionEntries) := DLDS.Flow.Kernel.evaluateAt (kernel productionList)
abbrev Valid (productionList : ProductionEntries) := DLDS.Flow.OnGraph.KernelCertificate.Valid (kernel productionList)
abbrev check (productionList : ProductionEntries) := DLDS.Flow.OnGraph.KernelCertificate.check (kernel productionList)


theorem generated_checked (productionList : ProductionEntries) (d : Graph) (valid : Valid productionList d) :
    check productionList d (DLDS.Flow.Certificate.generateFor (kernel productionList) d) = true :=
  (DLDS.Flow.OnGraph.KernelCertificate.check_iff _ _ _).mpr
    (DLDS.Flow.OnGraph.KernelCertificate.generated_formation _ _ valid)


end DLDS.Flow.ProductionRows



