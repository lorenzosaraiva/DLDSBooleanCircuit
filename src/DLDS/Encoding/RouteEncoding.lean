import DLDS.Encoding.ExactFormulaSupport
import DLDS.Encoding.ExactKeyedEncoding
import DLDS.Flow.Certificate.SelfCertifying
import DLDS.Flow.Grid.RouteCorrespondence

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Certificate.Local
namespace DLDS.Flow.GridToken

def basisGraph (d : Graph) (v : Vertex) : Graph := { d with NODES := v :: d.NODES }

/-- A route with its dependencies as a bit vector over the formulas of the graph. -/
structure Token (d : Graph) (v : Vertex) where
  dependency : DLDS.Flow.KeyedEval.Vector (basisGraph d v)
  residual : ColourPath
  deriving BEq, DecidableEq, ReflBEq, LawfulBEq

def encode (d : Graph) (v : Vertex) (route : _root_.DLDS.Flow.Routes.Route) : Token d v :=
  ⟨depVector (DLDS.Flow.RefinedEval.formulas (basisGraph d v)) route.1, route.2⟩

def decode (d : Graph) (v : Vertex) (token : Token d v) : _root_.DLDS.Flow.Routes.Route :=
  (_root_.DLDS.Flow.normalizeDep (DLDS.Flow.KeyedEval.decode (basisGraph d v) token.dependency), token.residual)

def pack (d : Graph) (v : Vertex) (routes : List _root_.DLDS.Flow.Routes.Route) : List (Token d v) :=
  (routes.map (encode d v)).eraseDups

def project (d : Graph) (v : Vertex) (tokens : List (Token d v)) : List _root_.DLDS.Flow.Routes.Route :=
  tokens.map (decode d v)

theorem basis_mem (d : Graph) (v : Vertex) (formula : Formula) :
    formula ∈ DLDS.Flow.RefinedEval.formulas (basisGraph d v) ↔
      formula = v.FORMULA ∨ formula ∈ DLDS.Flow.RefinedEval.formulas d := by
  simp [DLDS.Flow.RefinedEval.formulas, basisGraph]

theorem basis_same_on_nodes (d : Graph) (v : Vertex) (member : v ∈ d.NODES) :
    DLDS.Flow.RefinedEval.formulas (basisGraph d v) = DLDS.Flow.RefinedEval.formulas d := by
  apply canonicalDep_eq_of_depSetEq (normalizeDep_canonical _) (normalizeDep_canonical _)
  apply (depSetEq_eq_true_iff _ _).mpr
  intro formula
  change formula ∈ DLDS.Flow.RefinedEval.formulas (basisGraph d v) ↔ formula ∈ DLDS.Flow.RefinedEval.formulas d
  rw [basis_mem]
  constructor
  · rintro (rfl | present)
    · exact DLDS.Flow.FaithfulKeyed.node_formula_supported d v member
    · exact present
  · exact Or.inr


theorem decode_encode (d : Graph) (v : Vertex) (route : _root_.DLDS.Flow.Routes.Route)
    (canonical : CanonicalDep route.1)
    (supported : ∀ formula ∈ route.1, formula ∈ DLDS.Flow.RefinedEval.formulas (basisGraph d v)) :
    decode d v (encode d v route) = route := by
  apply Prod.ext
  · apply canonicalDep_eq_of_depSetEq (normalizeDep_canonical _) canonical
    apply (depSetEq_eq_true_iff _ _).mpr
    intro formula
    change formula ∈ _root_.DLDS.Flow.normalizeDep (DLDS.Flow.KeyedEval.decode (basisGraph d v)
        (depVector (DLDS.Flow.RefinedEval.formulas (basisGraph d v)) route.1)) ↔ formula ∈ route.1
    rw [mem_normalizeDep, DLDS.Flow.LambdaKeyed.decode_depVector_mem]
    exact ⟨And.right, fun present => ⟨supported formula present, present⟩⟩
  · rfl

theorem project_pack (d : Graph) (v : Vertex) (routes : List _root_.DLDS.Flow.Routes.Route)
    (faithful : ∀ route ∈ routes, decode d v (encode d v route) = route) :
    ListSetEq (project d v (pack d v routes)) routes := by
  intro route
  simp only [project, pack, List.mem_map, List.mem_eraseDups]
  constructor
  · rintro ⟨token, ⟨source, member, rfl⟩, equality⟩
    rw [faithful source member] at equality
    exact equality ▸ member
  · intro member
    exact ⟨encode d v route, ⟨route, member, rfl⟩, faithful route member⟩


theorem decode_dependency_empty_iff (d : Graph) (v : Vertex) (token : Token d v) :
    (decode d v token).1 = [] ↔ token.dependency.toList.all (!·) = true := by
  change _root_.DLDS.Flow.normalizeDep (DLDS.Flow.KeyedEval.decode (basisGraph d v) token.dependency) = [] ↔ _
  rw [DLDS.Flow.FlowBranchingGridBridge.normalizeDep_eq_nil_iff]
  exact DLDS.Flow.FaithfulKeyed.decode_eq_nil_iff _ _

/-- The cell is nonempty and every token in it is closed. -/
def cellClosedB (d : Graph) (v : Vertex) (tokens : List (Token d v)) : Bool :=
  !tokens.isEmpty && tokens.all fun token =>
    token.dependency.toList.all (!·) && token.residual.isEmpty

theorem cellClosed_iff (d : Graph) (v : Vertex) (tokens : List (Token d v)) :
    cellClosedB d v tokens = true ↔ DLDS.Flow.FaithfulKeyed.ClosedRoutes (project d v tokens) := by
  rw [DLDS.Flow.FaithfulKeyed.closedRoutes_iff_bool]
  simp only [cellClosedB, project, List.isEmpty_map, List.all_map, Function.comp_def,
    Bool.and_eq_true, List.all_eq_true, List.isEmpty_iff]
  constructor
  · rintro ⟨nonempty, closed⟩
    refine ⟨nonempty, ?_⟩
    intro token member
    exact ⟨(decode_dependency_empty_iff d v token).mpr (List.all_eq_true.mpr (closed token member).1),
      (closed token member).2⟩
  · rintro ⟨nonempty, closed⟩
    refine ⟨nonempty, ?_⟩
    intro token member
    exact ⟨List.all_eq_true.mp ((decode_dependency_empty_iff d v token).mp (closed token member).1),
      (closed token member).2⟩

end DLDS.Flow.GridToken
