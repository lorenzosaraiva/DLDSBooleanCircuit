import DLDS.Compression.Driver.ClosedPremise
import DLDS.Flow.Receiver.CombinedRoutesVerification


open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression

inductive Reason where | noRule | gateFailed | goalFailed
  deriving Repr, BEq, DecidableEq

structure Skip where
  phase : Phase
  left : Nat
  right : Nat
  reason : Reason
  message : String
  deriving Repr

structure Result where
  state : State
  events : List DLDS.Compression.SharingFamily.Event
  skipped : List Skip

def key (p : Vertex × Vertex) : Nat × Nat := (p.1.NUMBER,p.2.NUMBER)
def skippedB (skipped : List Skip) (pair : Nat × Nat) : Bool :=
  (skipped.map fun x => (x.left,x.right)).contains pair

def goalCheck (goal : Formula) (s : State) : Bool :=
  DLDS.hasGoal goal (_root_.DLDS.Compression.Output.exportState s).graph

def noRuleMessage (phase : Phase) (s : State) (u v : Vertex) : String :=
  match phase with
  | .mde => "second-phase action found no matching rule"
  | .mue => match DLDS.Compression.EmptyRoute.plan s.graph u v with
    | .error message => message
    | .ok _ => "rule plan returned, but node-count decrease check failed"


/-- The graph and the table of a proof tree before compression. -/
def initial (t : DLDS.NaturalDeduction.Tree) : State := ⟨ndTreeToGraph t,DLDS.Flow.ProductionRows.treeProductions t⟩


end DLDS.Compression
