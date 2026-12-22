import DLDS.Encoding.Package

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow

namespace DLDS.Encoding.BitCost
namespace Cost

def numeral (n : Nat) := 2*n.size+1
def list (cost : α → Nat) (xs : List α) := numeral xs.length+(xs.map cost).sum
def formula : Formula → Nat
  | .atom s => 1+list (fun c : Char => numeral c.toNat) s.toList
  | .implication a b => 1+formula a+formula b
def vertex (v : Vertex) := numeral v.NUMBER+numeral v.LEVEL+formula v.FORMULA+2+list numeral v.PAST
def deduction (e : Deduction) := vertex e.START+vertex e.END+numeral e.COLOUR+list formula e.DEPENDENCY
def ancestor (a : Ancestral) := vertex a.START+vertex a.END+list numeral a.COLOURS
def graph (d : Graph) := list vertex d.NODES+list deduction d.EDGES+list ancestor d.PATHS
def use (u : Use Vertex) := vertex u.port+numeral u.colour+list formula u.label
def seed : Seed Vertex → Nat
  | .plain => 1
  | .addressed v w => 1+vertex v+list numeral w
def rule : DLDS.Flow.ProductionRows.Production → Nat
  | .hyp ss => 1+list seed ss
  | .intro a u ss => 2+formula a+use u+list seed ss
  | .elim ma mi ss => 2+use ma+use mi+list seed ss
def entry (e : Vertex × DLDS.Flow.ProductionRows.Production) := vertex e.1+rule e.2
def productionList (xs : DLDS.Flow.ProductionRows.ProductionEntries) := list entry xs
def route (r : _root_.DLDS.Flow.Routes.Route) := list formula r.1+list numeral r.2
def row (r : Vertex × List _root_.DLDS.Flow.Routes.Route) := vertex r.1+list route r.2
def certificate (c : _root_.DLDS.Flow.Certificate) := graph c.graph+list row c.rows
def package (p : DLDS.Package) := graph p.graph+productionList p.productionList+certificate p.certificate

end Cost

theorem measured_list (c : Codec α) (cost : α → Nat)
    (h : ∀ x, (c.encode x).length = cost x) (xs : List α) :
    ((list c).encode xs).length = DLDS.Encoding.BitCost.Cost.list cost xs := by
  simp [list_length,DLDS.Encoding.BitCost.Cost.list,DLDS.Encoding.BitCost.Cost.numeral,h]

theorem formula_length (f : Formula) : (formula.encode f).length = DLDS.Encoding.BitCost.Cost.formula f := by
  induction f with
  | atom s =>
    simp [formula,encodeFormula,string,mapCodec,list_length,character,natural_length,
      DLDS.Encoding.BitCost.Cost.formula,DLDS.Encoding.BitCost.Cost.list,DLDS.Encoding.BitCost.Cost.numeral]
    omega
  | implication a b ha hb =>
    change (true::(formula.encode a ++ formula.encode b)).length = _
    simp [DLDS.Encoding.BitCost.Cost.formula,ha,hb,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm]

theorem vertex_length (v : Vertex) : (vertex.encode v).length = DLDS.Encoding.BitCost.Cost.vertex v := by
  simp only [vertex,mapCodec,pair,boolean,List.length_append,List.length_singleton,
    list_length,natural_length,formula_length,DLDS.Encoding.BitCost.Cost.vertex,DLDS.Encoding.BitCost.Cost.list,DLDS.Encoding.BitCost.Cost.numeral]
  have numeral_eq : DLDS.Encoding.BitCost.Cost.numeral = (fun x => 2*x.size+1) := rfl
  rw [numeral_eq]
  omega

theorem deduction_length (e : Deduction) : (deduction.encode e).length = DLDS.Encoding.BitCost.Cost.deduction e := by
  simp only [deduction,mapCodec,pair,List.length_append,vertex_length,natural_length,
    measured_list formula DLDS.Encoding.BitCost.Cost.formula formula_length,DLDS.Encoding.BitCost.Cost.deduction,DLDS.Encoding.BitCost.Cost.numeral]
  omega

theorem ancestor_length (a : Ancestral) : (ancestor.encode a).length = DLDS.Encoding.BitCost.Cost.ancestor a := by
  simp only [ancestor,mapCodec,pair,List.length_append,vertex_length,
    measured_list natural DLDS.Encoding.BitCost.Cost.numeral natural_length,DLDS.Encoding.BitCost.Cost.ancestor]
  omega

theorem graph_length (d : Graph) : (graph.encode d).length = DLDS.Encoding.BitCost.Cost.graph d := by
  simp only [graph,mapCodec,pair,List.length_append,
    measured_list vertex DLDS.Encoding.BitCost.Cost.vertex vertex_length,
    measured_list deduction DLDS.Encoding.BitCost.Cost.deduction deduction_length,
    measured_list ancestor DLDS.Encoding.BitCost.Cost.ancestor ancestor_length,DLDS.Encoding.BitCost.Cost.graph]
  omega

theorem use_length (u : Use Vertex) : (use.encode u).length = DLDS.Encoding.BitCost.Cost.use u := by
  simp only [use,mapCodec,pair,List.length_append,vertex_length,natural_length,
    measured_list formula DLDS.Encoding.BitCost.Cost.formula formula_length,DLDS.Encoding.BitCost.Cost.use,DLDS.Encoding.BitCost.Cost.numeral]
  omega

theorem seed_length (s : Seed Vertex) : (seed.encode s).length = DLDS.Encoding.BitCost.Cost.seed s := by
  cases s <;> simp only [seed,mapCodec,sum,unit,pair,List.length_cons,List.length_nil,
    List.length_append,vertex_length,measured_list natural DLDS.Encoding.BitCost.Cost.numeral natural_length,DLDS.Encoding.BitCost.Cost.seed] <;> omega

theorem rule_length (p : DLDS.Flow.ProductionRows.Production) : (rule.encode p).length = DLDS.Encoding.BitCost.Cost.rule p := by
  cases p <;> simp only [rule,mapCodec,sum,pair,List.length_cons,List.length_append,
    formula_length,use_length,measured_list seed DLDS.Encoding.BitCost.Cost.seed seed_length,DLDS.Encoding.BitCost.Cost.rule] <;> omega

theorem entry_length (e : Vertex × DLDS.Flow.ProductionRows.Production) : (entry.encode e).length = DLDS.Encoding.BitCost.Cost.entry e := by
  simp [entry,pair,vertex_length,rule_length,DLDS.Encoding.BitCost.Cost.entry]
theorem productionList_length (xs : DLDS.Flow.ProductionRows.ProductionEntries) : (productionList.encode xs).length = DLDS.Encoding.BitCost.Cost.productionList xs :=
  measured_list entry DLDS.Encoding.BitCost.Cost.entry entry_length xs
theorem route_length (r : _root_.DLDS.Flow.Routes.Route) : (route.encode r).length = DLDS.Encoding.BitCost.Cost.route r := by
  simp only [route,pair,List.length_append,measured_list formula DLDS.Encoding.BitCost.Cost.formula formula_length,
    measured_list natural DLDS.Encoding.BitCost.Cost.numeral natural_length,DLDS.Encoding.BitCost.Cost.route]
theorem row_length (r : Vertex × List _root_.DLDS.Flow.Routes.Route) : (row.encode r).length = DLDS.Encoding.BitCost.Cost.row r := by
  simp only [row,pair,List.length_append,vertex_length,measured_list route DLDS.Encoding.BitCost.Cost.route route_length,DLDS.Encoding.BitCost.Cost.row]
theorem certificate_length (c : _root_.DLDS.Flow.Certificate) :
    (certificate.encode c).length = DLDS.Encoding.BitCost.Cost.certificate c := by
  simp only [certificate,mapCodec,pair,List.length_append,graph_length,
    measured_list row DLDS.Encoding.BitCost.Cost.row row_length,DLDS.Encoding.BitCost.Cost.certificate]

/-- Exact bit count, including the certificate's repeated graph and all full copies. -/
theorem package_length (p : DLDS.Package) :
    (package.encode p).length = DLDS.Encoding.BitCost.Cost.package p := by
  simp only [package,mapCodec,pair,List.length_append,graph_length,productionList_length,
    certificate_length,DLDS.Encoding.BitCost.Cost.package]
  omega

end DLDS.Encoding.BitCost
