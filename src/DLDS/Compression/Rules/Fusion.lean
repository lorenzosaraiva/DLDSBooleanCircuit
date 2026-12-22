import DLDS.Compression.Rules.MUE
import DLDS.Flow.Routes.ProductionRows

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
namespace DLDS.Compression.Fusion

/-- A graph with its table of rule applications, during compression. -/
structure State where
  graph : Graph
  productionList : ProductionEntries

def location (u v : Vertex) := _root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint u v (DLDS.Compression.Contraction.replacement u v)

def addresses (d : Graph) (v : Vertex) : List (Seed Vertex) :=
  (d.PATHS.filter fun a => a.END == v).map fun a => .addressed a.START a.COLOURS

/-- Moves the port to its replacement and chooses the colour from the side of the contraction. The edge case clears the label on either merged port. -/
def transportUse (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) (use : Use Vertex) : Use Vertex :=
  let colour := if use.port == u then
      if p.edgeCase then 0 else if p.leftKind == .extended then use.colour else p.leftColour
    else if use.port == v then if p.edgeCase then 0 else p.rightColour else use.colour
  let label := if p.edgeCase && (use.port == u || use.port == v) then [] else use.label
  ⟨location u v use.port,colour,label⟩

def transportProduction (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (entry : Vertex × Production) : Production :=
  let seeds := addresses d (location u v entry.1)
  match entry.2 with
  | .hyp _ => .hyp (.plain :: seeds)
  | .intro a input _ => .intro a (transportUse u v p input) seeds
  | .elim major minor _ => .elim (transportUse u v p major) (transportUse u v p minor) seeds

def applyPlan (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) : State :=
  let d := DLDS.Compression.Contraction.rewrite s.graph u v p
  ⟨d,s.productionList.map fun entry => (location u v entry.1,transportProduction d u v p entry)⟩


theorem addresses_bound (d : Graph) (v : Vertex) (a : Seed Vertex) (member : a ∈ addresses d v) :
    seedBoundB d v a = true := by
  obtain ⟨record,hr,rfl⟩ := List.mem_map.mp member
  have h := List.mem_filter.mp hr
  have eq : record.END = v := by simpa using h.2
  cases record
  subst v
  simpa [seedBoundB,List.contains_iff_mem] using h.1


theorem fused_uses_equal (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (fusion : p.edgeCase = true) (left right : Use Vertex)
    (hl : left.port = u) (hr : right.port = v) :
    transportUse u v p left = transportUse u v p right := by
  simp [transportUse,hl,hr,fusion,location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]


def transportDeduction (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) (e : Deduction) : Deduction :=
  let use := transportUse u v p ⟨e.START,e.COLOUR,e.DEPENDENCY⟩
  edge use.port (location u v e.END) use.colour use.label

theorem common_deductions_identified (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (fusion : p.edgeCase=true) (left right : Deduction)
    (hl : left.START=u) (hr : right.START=v) (common : left.END=right.END) :
    transportDeduction u v p left=transportDeduction u v p right := by
  unfold transportDeduction
  rw [fused_uses_equal u v p fusion ⟨left.START,left.COLOUR,left.DEPENDENCY⟩
    ⟨right.START,right.COLOUR,right.DEPENDENCY⟩ hl hr,common]


end DLDS.Compression.Fusion

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
namespace DLDS.Compression.Fusion


theorem location_formula (u v : Vertex) (same : u.FORMULA=v.FORMULA) (x : Vertex) :
    (location u v x).FORMULA=x.FORMULA := by
  by_cases hu : x=u <;> by_cases hv : x=v <;>
    simp_all [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement]


end DLDS.Compression.Fusion

end
