import DLDS.Encoding.DecodeFormula
import DLDS.Encoding.PackageBits
import DLDS.Compression.Quotient.Size

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.StoredPayload
open DLDS.Search.Circuit.Permitted
namespace DLDS.Encoding.BitCost
namespace Bounds


theorem numeral_width (n : Nat) : DLDS.Encoding.BitCost.Cost.numeral n ≤ 68*widthFor n := by
  have h : n.size ≤ widthFor n :=
    Nat.size_le.mpr (Nat.lt_pow_succ_log_self (by decide : 1<2) n)
  have positive : 1 ≤ widthFor n := by unfold widthFor; omega
  unfold DLDS.Encoding.BitCost.Cost.numeral
  omega

theorem numeral_prefix (n : Nat) : DLDS.Encoding.BitCost.Cost.numeral n ≤ 2*n+1 := by
  have := _root_.DLDS.Encoding.BitCost.Decode.size_self n
  unfold DLDS.Encoding.BitCost.Cost.numeral
  omega

theorem list_scale (small large : α → Nat) (xs : List α)
    (each : ∀ x ∈ xs, small x ≤ 68*large x) :
    DLDS.Encoding.BitCost.Cost.list small xs ≤ 68*DLDS.Compression.CoherentQuotient.Size.listCost large xs := by
  have bound : (xs.map small).sum ≤ 68*(xs.map large).sum := by
    induction xs with
    | nil => simp
    | cons x xs ih =>
      have head := each x (by simp)
      have tail := ih (fun a ha => each a (by simp [ha]))
      simp only [List.map_cons,List.sum_cons]
      omega
  have framing : DLDS.Compression.CoherentQuotient.Size.listCost large xs = 1+xs.length+(xs.map large).sum := by
    simp [DLDS.Compression.CoherentQuotient.Size.listCost,List.sum_map_add,Nat.add_assoc]
  have header := numeral_prefix xs.length
  rw [framing]
  unfold DLDS.Encoding.BitCost.Cost.list
  omega

theorem character_bound (c : Char) : DLDS.Encoding.BitCost.Cost.numeral c.toNat ≤ 65 := by
  have h : c.toNat.size ≤ 32 := Nat.size_le.mpr c.val.toBitVec.isLt
  unfold DLDS.Encoding.BitCost.Cost.numeral
  omega

theorem formula_weight (f : Formula) : DLDS.Encoding.BitCost.Cost.formula f ≤ 68*formulaWeight f := by
  induction f with
  | atom s =>
    have head := numeral_prefix s.toList.length
    have chars := DLDS.Search.Circuit.sum_map_bound s.toList
      (fun c : Char => DLDS.Encoding.BitCost.Cost.numeral c.toNat) 65 (fun c _ => character_bound c)
    simp only [String.length_toList] at head chars
    simp only [DLDS.Encoding.BitCost.Cost.formula,DLDS.Encoding.BitCost.Cost.list,String.length_toList,formulaWeight]
    omega
  | implication a b ha hb =>
    simp only [DLDS.Encoding.BitCost.Cost.formula,formulaWeight]
    omega

theorem formula_bound (f : Formula) : DLDS.Encoding.BitCost.Cost.formula f ≤ 68*DLDS.Compression.CoherentQuotient.Size.formulaCost f := by
  have := formula_weight f
  unfold DLDS.Compression.CoherentQuotient.Size.formulaCost
  omega

theorem vertex_bound (v : Vertex) : DLDS.Encoding.BitCost.Cost.vertex v ≤ 68*DLDS.Compression.CoherentQuotient.Size.vertexCost v := by
  have n := numeral_width v.NUMBER
  have l := numeral_width v.LEVEL
  have f := formula_bound v.FORMULA
  have p := list_scale DLDS.Encoding.BitCost.Cost.numeral widthFor v.PAST (fun a _ => numeral_width a)
  unfold DLDS.Encoding.BitCost.Cost.vertex DLDS.Compression.CoherentQuotient.Size.vertexCost
  omega

theorem deduction_bound (e : Deduction) : DLDS.Encoding.BitCost.Cost.deduction e ≤ 68*DLDS.Compression.CoherentQuotient.Size.deductionCost e := by
  have s := vertex_bound e.START
  have t := vertex_bound e.END
  have c := numeral_width e.COLOUR
  have l := list_scale DLDS.Encoding.BitCost.Cost.formula DLDS.Compression.CoherentQuotient.Size.formulaCost e.DEPENDENCY (fun f _ => formula_bound f)
  unfold DLDS.Encoding.BitCost.Cost.deduction DLDS.Compression.CoherentQuotient.Size.deductionCost
  omega

theorem ancestor_bound (a : Ancestral) : DLDS.Encoding.BitCost.Cost.ancestor a ≤ 68*DLDS.Compression.CoherentQuotient.Size.ancestorCost a := by
  have s := vertex_bound a.START
  have t := vertex_bound a.END
  have w := list_scale DLDS.Encoding.BitCost.Cost.numeral widthFor a.COLOURS (fun n _ => numeral_width n)
  unfold DLDS.Encoding.BitCost.Cost.ancestor DLDS.Compression.CoherentQuotient.Size.ancestorCost
  omega

theorem graph_bound (d : Graph) : DLDS.Encoding.BitCost.Cost.graph d ≤ 68*DLDS.Compression.CoherentQuotient.Size.graphCost d := by
  have ns := list_scale DLDS.Encoding.BitCost.Cost.vertex DLDS.Compression.CoherentQuotient.Size.vertexCost d.NODES (fun v _ => vertex_bound v)
  have es := list_scale DLDS.Encoding.BitCost.Cost.deduction DLDS.Compression.CoherentQuotient.Size.deductionCost d.EDGES (fun e _ => deduction_bound e)
  have as' := list_scale DLDS.Encoding.BitCost.Cost.ancestor DLDS.Compression.CoherentQuotient.Size.ancestorCost d.PATHS (fun a _ => ancestor_bound a)
  unfold DLDS.Encoding.BitCost.Cost.graph DLDS.Compression.CoherentQuotient.Size.graphCost
  omega


theorem route_bound (r : _root_.DLDS.Flow.Routes.Route) : DLDS.Encoding.BitCost.Cost.route r ≤ 68*DLDS.Compression.CoherentQuotient.Size.routeCost r := by
  have d := list_scale DLDS.Encoding.BitCost.Cost.formula DLDS.Compression.CoherentQuotient.Size.formulaCost r.1 (fun f _ => formula_bound f)
  have w := list_scale DLDS.Encoding.BitCost.Cost.numeral widthFor r.2 (fun n _ => numeral_width n)
  unfold DLDS.Encoding.BitCost.Cost.route DLDS.Compression.CoherentQuotient.Size.routeCost
  omega
theorem row_bound (r : Vertex × List _root_.DLDS.Flow.Routes.Route) : DLDS.Encoding.BitCost.Cost.row r ≤ 68*DLDS.Compression.CoherentQuotient.Size.rowCost r := by
  have v := vertex_bound r.1
  have rs := list_scale DLDS.Encoding.BitCost.Cost.route DLDS.Compression.CoherentQuotient.Size.routeCost r.2 (fun x _ => route_bound x)
  unfold DLDS.Encoding.BitCost.Cost.row DLDS.Compression.CoherentQuotient.Size.rowCost
  omega
theorem certificate_bound (c : _root_.DLDS.Flow.Certificate) :
    DLDS.Encoding.BitCost.Cost.certificate c ≤ 68*DLDS.Compression.CoherentQuotient.Size.certificateCost c := by
  have d := graph_bound c.graph
  have rs := list_scale DLDS.Encoding.BitCost.Cost.row DLDS.Compression.CoherentQuotient.Size.rowCost c.rows (fun x _ => row_bound x)
  unfold DLDS.Encoding.BitCost.Cost.certificate DLDS.Compression.CoherentQuotient.Size.certificateCost
  omega


end Bounds
end DLDS.Encoding.BitCost
