import DLDS.Compression.Rules.Fusion

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
namespace DLDS.Compression.SharingActions
open DLDS.Compression.Fusion

def mdeProductions (d : Graph) (u v : Vertex) (xs : ProductionEntries) : ProductionEntries :=
  let loc := DLDS.Compression.MixedEliminationContraction.replaceEndpoint u v (DLDS.Compression.MixedEliminationContraction.replacement u v)
  xs.map fun (target,prod) =>
    let mapped := prod.map loc
    let seeds := addresses d (loc target)
    (loc target,match mapped with
    | .hyp _ => .hyp (.plain::seeds)
    | .intro a input _ => .intro a input seeds
    | .elim major minor _ => .elim major minor seeds)

def supported (p : DLDS.Compression.Contraction.Plan) : Bool :=
  (p.rightKind==.elimination || p.rightKind==.hypothesis) &&
  (p.leftKind==.elimination || p.leftKind==.hypothesis || p.leftKind==.extended)


def authorized (s : State) : Bool := s.productionList.all fun (v,p) =>
  s.graph.NODES.contains v && authorizedB s.graph v p


end DLDS.Compression.SharingActions

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
namespace DLDS.Compression.Adaptive

def pairs : List Vertex → List (Vertex × Vertex)
  | [] => []
  | u::rest => (rest.filter fun v => u != v && u.LEVEL == v.LEVEL && u.FORMULA == v.FORMULA).map
      (fun v => (u,v)) ++ pairs rest

def Normal (d : Graph) : Prop := pairs d.NODES = []


theorem removed_lt (xs : List Vertex) (v : Vertex) (listed : v ∈ xs) :
    (xs.filter fun x => x != v).length < xs.length := by
  induction xs with
  | nil => cases listed
  | cons x xs ih =>
    by_cases eq : x=v
    · subst x
      simpa using Nat.lt_succ_of_le (List.length_filter_le (fun x => x != v) xs)
    · have hv : v ∈ xs := by simpa [eq,Ne.symm eq] using listed
      simpa [eq] using Nat.succ_lt_succ (ih hv)


theorem deduction_decreases (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (listed : v ∈ s.graph.NODES) :
    (applyPlan s u v p).graph.NODES.length < s.graph.NODES.length := by
  simpa [applyPlan,DLDS.Compression.Contraction.rewrite] using removed_lt s.graph.NODES v listed

theorem mde_decreases (s : State) (u v : Vertex) (a b : Deduction)
    (listed : v ∈ s.graph.NODES) :
    (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v a b).NODES.length < s.graph.NODES.length := by
  simpa [DLDS.Compression.MixedEliminationContraction.rewrite] using removed_lt s.graph.NODES v listed

structure Action (s : State) where
  left : Vertex
  right : Vertex
  name : String
  next : State
  decreases : next.graph.NODES.length < s.graph.NODES.length


end DLDS.Compression.Adaptive

end
