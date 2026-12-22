import DLDS.Compression.Driver.ScanState


open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Compression (Reason Skip Result key skippedB goalCheck)

namespace DLDS.Compression.DistinctUses

def hasSharedAndSeparateConsumers (d : Graph) (u v : Vertex) : Bool :=
  match _root_.DLDS.Compression.MixedEliminationContraction.outgoing d v with
  | [ro] =>
    (_root_.DLDS.Compression.MixedEliminationContraction.outgoing d u).any (fun e => e.END == ro.END) &&
    (_root_.DLDS.Compression.MixedEliminationContraction.outgoing d u).any (fun e => e.END != ro.END)
  | _ => false

/-- Match with a distinct consumer, then restore the full outgoing record. -/
def distinctPlanUsing
    (matcher : Graph → Vertex → Vertex → Except String DLDS.Compression.Contraction.Plan)
    (d : Graph) (u v : Vertex) : Except String DLDS.Compression.Contraction.Plan := do
  let [ro] := _root_.DLDS.Compression.MixedEliminationContraction.outgoing d v | throw "right outgoing is not singleton"
  let freshNumber := (d.NODES.map Vertex.NUMBER).foldl max 0 + 1
  let consumer := { ro.END with NUMBER := freshNumber }
  let view : Graph := dlds (d.NODES ++ [consumer])
    (d.EDGES.map fun e => if e == ro then { e with END := consumer } else e) d.PATHS
  let p ← matcher view u v
  if p.edgeCase then throw "distinct-use matching returned a common-use template"
  return { p with rightOutgoing := ro }

def distinctPlan (d : Graph) (u v : Vertex) : Except String DLDS.Compression.Contraction.Plan :=
  match distinctPlanUsing DLDS.Compression.Contraction.plan d u v with
  | .ok p => .ok p
  | .error _ => distinctPlanUsing DLDS.Compression.EmptyRoute.plan d u v

def plan (s : State) (u v : Vertex) : Except String State := do
  if !hasSharedAndSeparateConsumers s.graph u v then
    throw "shared and separate consumers are required"
  let p ← distinctPlan s.graph u v
  return DLDS.Compression.Ancestry.deduction s u v p


/-- The terminating scan is parameterized by a decreasing guarded action. -/
def scanWith (phase : Phase)
    (step : (s : State) → Vertex → Vertex → Except (Reason × String) (DLDS.Compression.Adaptive.Action s))
    (s : State) (skipped : List Skip) (todo : List (Vertex × Vertex)) : DLDS.Compression.Result :=
  match todo with
  | [] => ⟨s, [], skipped.reverse⟩
  | (u,v)::rest =>
    if skippedB skipped (key (u,v)) then
      scanWith phase step s skipped rest
    else match step s u v with
      | .error (reason,message) =>
        scanWith phase step s (⟨phase,u.NUMBER,v.NUMBER,reason,message⟩::skipped) rest
      | .ok a =>
        let r := scanWith phase step a.next skipped (pending phase a.next.graph)
        ⟨r.state, ⟨phase,u.NUMBER,v.NUMBER,a.name⟩::r.events, r.skipped⟩
termination_by (s.graph.NODES.length,todo.length)
decreasing_by
  all_goals simp only [List.length_cons]
  all_goals first
    | exact Prod.Lex.right _ (by omega)
    | exact Prod.Lex.left _ _ a.decreases


end DLDS.Compression.DistinctUses
