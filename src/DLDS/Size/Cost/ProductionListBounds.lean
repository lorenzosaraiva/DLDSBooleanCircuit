import DLDS.Flow.SeedFirst.Selection
import DLDS.Size.Cost.VerifyTerminal

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost
namespace DLDS.Size.VerifyCost


theorem words_length (e z : Bool) (tail : ColourPath) (ss : List (Seed Vertex)) :
    (DLDS.Flow.SeedFirstProduction.words e z tail ss).length ≤ ss.length+1 := by
  unfold DLDS.Flow.SeedFirstProduction.words continuations
  split
  · simp
  · split <;> simp


theorem route_positive (r : _root_.DLDS.Flow.Routes.Route) : 1 ≤ DLDS.Encoding.BitCost.Cost.route r := by
  unfold DLDS.Encoding.BitCost.Cost.route DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral; omega

theorem row_routes (rs : _root_.DLDS.Flow.Routes.Rows) (v : Vertex) :
    (DLDS.Flow.Kernel.lookup rs v).length ≤ DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.row rs := by
  unfold DLDS.Flow.Kernel.lookup _root_.DLDS.Flow.Routes.Rows.lookup?
  cases h : rs.find? (fun e => e.1 == v) with
  | none => simp
  | some e =>
    have he : e ∈ rs := List.mem_of_find?_eq_some h
    have hc := member_cost DLDS.Encoding.BitCost.Cost.row rs e he
    have hl := list_count DLDS.Encoding.BitCost.Cost.route route_positive e.2
    simp only [Option.map_some,Option.getD_some]
    have lh : e.2.length ≤ DLDS.Encoding.BitCost.Cost.row e := by unfold DLDS.Encoding.BitCost.Cost.row DLDS.Encoding.BitCost.Cost.list; omega
    exact lh.trans hc

theorem seed_positive (s : Seed Vertex) : 1 ≤ DLDS.Encoding.BitCost.Cost.seed s := by
  cases s <;> simp only [DLDS.Encoding.BitCost.Cost.seed] <;> omega

theorem rule_seeds (p : DLDS.Flow.ProductionRows.Production) : p.seeds.length ≤ DLDS.Encoding.BitCost.Cost.rule p := by
  have aux (ss : List (Seed Vertex)) : ss.length ≤ DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.seed ss := by
    have := list_count DLDS.Encoding.BitCost.Cost.seed seed_positive ss
    unfold DLDS.Encoding.BitCost.Cost.list; omega
  cases p with
  | hyp ss => have := aux ss; simp only [Rule.seeds,DLDS.Encoding.BitCost.Cost.rule]; omega
  | intro a u ss => have := aux ss; simp only [Rule.seeds,DLDS.Encoding.BitCost.Cost.rule]; omega
  | elim ma mi ss => have := aux ss; simp only [Rule.seeds,DLDS.Encoding.BitCost.Cost.rule]; omega

theorem entry_positive (e : Vertex × DLDS.Flow.ProductionRows.Production) : 1 ≤ DLDS.Encoding.BitCost.Cost.entry e := by
  unfold DLDS.Encoding.BitCost.Cost.entry DLDS.Encoding.BitCost.Cost.vertex; omega


end DLDS.Size.VerifyCost

end
section
open DLDS.Encoding.BitCost
namespace DLDS.Size.VerifyCost

def inputSize (goal : Formula) (bs : _root_.DLDS.Encoding.BitCost.Bits) := 1+bs.length+DLDS.Encoding.BitCost.Cost.formula goal


theorem decoded_terminal (goal : Formula) (bs : _root_.DLDS.Encoding.BitCost.Bits) (p : DLDS.Package)
    (h : package.decode bs = some p) :
    (terminalRun goal p.graph).2 ≤ 160*(inputSize goal bs)^3 := by
  have hs := DLDS.Encoding.BitCost.Decode.decoded_size bs p h
  have hg : DLDS.Encoding.BitCost.Cost.graph p.graph ≤ bs.length := by unfold DLDS.Encoding.BitCost.Cost.package at hs; omega
  apply (terminal_bound goal p.graph).trans
  unfold inputSize
  gcongr


end DLDS.Size.VerifyCost

end
