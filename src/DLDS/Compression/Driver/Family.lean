import DLDS.Flow.Certificate.Mixed
import DLDS.Compression.Driver.ContractionActions
import DLDS.Compression.Export.PastErasureDomain
import DLDS.Compression.Rules.Fan
import DLDS.Compression.Rules.JointRecolour
import DLDS.Flow.OccurrenceCover.Flow.Tree
import DLDS.Flow.SeedFirst.Selection

 



open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
open DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Compression.SharingFamily

/-- Distinguishes the MUE and MDE phases of the sharing-family driver. -/
inductive Phase where | mue | mde deriving Repr, BEq, DecidableEq
inductive Status where | complete | blocked | semanticFailure deriving Repr, BEq, DecidableEq
structure Event where
  phase : Phase
  left : Nat
  right : Nat
  name : String
  deriving Repr
structure Result where
  state : State
  phase : Phase
  status : Status
  events : List Event

def pureHyp (d : Graph) (v : Vertex) : Bool :=
  v.HYPOTHESIS && (DLDS.Compression.MixedEliminationContraction.incoming d v).isEmpty

def pending (phase : Phase) (d : Graph) : List (Vertex × Vertex) :=
  ((DLDS.Compression.Adaptive.pairs d.NODES).filter fun p =>
    phase == .mde || !(pureHyp d p.1 && pureHyp d p.2)).mergeSort
      (fun p q => p.1.LEVEL ≤ q.1.LEVEL)

/-- Requires a fan plan with a common deduction, applies its test on the common uses, and fuses the vertices. It recolours the mapped common deduction if the support test succeeds. -/
def joint (s : State) (u v : Vertex) : Option State := do
  let p ← (DLDS.Compression.Fan.plan s u v).toOption
  let common::_ := p.common | none
  if p.common.length ≥ p.priorUses.length && !(common.COLOUR == 0 && common.DEPENDENCY.isEmpty)
    then none else do
    let fused := DLDS.Compression.Fan.applyPlan s u v p
    let selected := _root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common
    if DLDS.Compression.JointRecolour.supportedB fused.graph selected then
      some (DLDS.Compression.JointRecolour.apply fused selected)
    else none

/-- Combines the moved ancestral records with the parent records after endpoint substitution, removes duplicates, and transports the production list to the resulting graph. -/
def mdeState (s : State) (u v : Vertex) (moved : Graph) : State :=
  let fresh := DLDS.Compression.MixedEliminationContraction.replacement u v
  let prior := s.graph.PATHS.map fun a => path
    (DLDS.Compression.MixedEliminationContraction.replaceEndpoint u v fresh a.START)
    (DLDS.Compression.MixedEliminationContraction.replaceEndpoint u v fresh a.END) a.COLOURS
  let d := dlds moved.NODES moved.EDGES ((moved.PATHS ++ prior).eraseDups)
  ⟨d,DLDS.Compression.SharingActions.mdeProductions d u v s.productionList⟩

/-- Checks the equal-level hypothesis pair, outgoing uses and ancestral incidences, then rewrites the graph and transports its table on success. -/
def mdeExtended (s : State) (u v : Vertex) : Option State := do
  if !(u != v && u.FORMULA == v.FORMULA && u.LEVEL == v.LEVEL && 0 < u.LEVEL &&
      pureHyp s.graph u && pureHyp s.graph v && !v.COLLAPSED) then none else do
    let left::rest := DLDS.Compression.MixedEliminationContraction.outgoing s.graph u | none
    let [right] := DLDS.Compression.MixedEliminationContraction.outgoing s.graph v | none
    if !(u.COLLAPSED || rest.isEmpty) then none else do
      if !((left::rest).all (DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge s.graph u) &&
          DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge s.graph v right) then none else do
        if s.graph.PATHS.any (fun a => a.START == u || a.START == v) then none else do
          let arrivals := fun x => (DLDS.Compression.MixedEliminationContraction.arriving s.graph x).all fun a =>
            a.COLOURS.head? == some 0 && s.graph.NODES.contains a.START && a.START.LEVEL < x.LEVEL
          if !(arrivals v && arrivals u)
            then none else
            let d := DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v left right
            some (mdeState s u v d)

def next (phase : Phase) (s : State) (u v : Vertex) : Option (String × State) :=
  match phase with
  | .mue =>
    match DLDS.Compression.Contraction.plan s.graph u v with
    | .ok p => if DLDS.Compression.SharingActions.supported p then some (p.ruleName,applyPlan s u v p) else none
    | .error _ => (joint s u v).map fun d => ("joint-common-lambda",d)
  | .mde =>
    match DLDS.Compression.MixedEliminationContraction.applyPair s.graph u v with
    | some (tag,d) => some (reprStr tag++"+retained-addresses",mdeState s u v d)
    | none => (mdeExtended s u v).map fun d => ("MDE-exhausted-or-fan+retained-addresses",d)

def action (phase : Phase) (s : State) (u v : Vertex) : Option (DLDS.Compression.Adaptive.Action s) := do
  let (name,d) ← next phase s u v
  if smaller : d.graph.NODES.length < s.graph.NODES.length then
    some ⟨u,v,name,d,smaller⟩
  else none


def initial (k : Nat) : State :=
  ⟨ndTreeToGraph (DLDS.Size.SharingFamily.tree k),treeProductions (DLDS.Size.SharingFamily.tree k)⟩


def certificate (s : State) : _root_.DLDS.Flow.Certificate :=
  ⟨s.graph,_root_.DLDS.Flow.Kernel.computedRows (DLDS.Flow.SeedFirstProduction.kernel s.productionList)
    s.graph (stdFuel s.graph)⟩

theorem certificate_eq (s : State) : certificate s=
    DLDS.Flow.Certificate.generateFor (DLDS.Flow.SeedFirstProduction.kernel s.productionList) s.graph :=
  DLDS.Flow.OnGraph.KernelCertificate.shared_certificate_eq _ _

def sharedGate (s : State) : Bool :=
  DLDS.Compression.MixedEliminationContraction.uniqueNumbers s.graph && DLDS.Compression.SharingActions.authorized s &&
  DLDS.Flow.Certificate.check (DLDS.Flow.SeedFirstProduction.kernel s.productionList) s.graph (certificate s)


end DLDS.Compression.SharingFamily
