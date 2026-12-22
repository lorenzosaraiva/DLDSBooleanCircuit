import DLDS.Flow.Receiver.PriorityVerification
import DLDS.Size.Cost.VerifyEquality

 

open DLDS.Encoding.BitCost
namespace DLDS.Size.VerifyCost

/-- Full outgoing list, including allocation, as in Graph.neighborhood.outgoing.loop. -/
def outgoingRun (v : Vertex) : List Deduction → List Deduction × Nat
  | [] => ([],8)
  | e::es =>
      let c := vertexRun e.START v
      let t := outgoingRun v es
      (if c.1 then e::t.1 else t.1,8+c.2+t.2)

theorem outgoing_result (v : Vertex) (es : List Deduction) :
    (outgoingRun v es).1 = Graph.neighborhood.outgoing.loop v es := by
  induction es with
  | nil => rfl
  | cons e es ih => simp only [outgoingRun,vertex_result,ih,Graph.neighborhood.outgoing.loop,decide_eq_true_eq]

theorem outgoing_bound (v : Vertex) (es : List Deduction) (K : Nat)
    (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) (he : ∀ e ∈ es, DLDS.Encoding.BitCost.Cost.vertex e.START ≤ K) :
    (outgoingRun v es).2 ≤ es.length*(8+64*K)+8 := by
  induction es with
  | nil => simp [outgoingRun]
  | cons e es ih =>
    have hc := vertex_bound e.START v
    have hs := he e (by simp)
    have ht := ih (fun x hx => he x (by simp [hx]))
    simp only [outgoingRun,List.length_cons]
    nlinarith

def goalNodesRun (es : List Deduction) (goal : Formula) : List Vertex → Bool × Nat
  | [] => (false,8)
  | v::vs =>
      let o := outgoingRun v es
      let c := if o.1.isEmpty then formulaRun v.FORMULA goal else (false,0)
      if c.1 then (true,8+o.2+c.2)
      else let t := goalNodesRun es goal vs; (t.1,8+o.2+c.2+t.2)

theorem goalNodes_result (es : List Deduction) (goal : Formula) (vs : List Vertex) :
    (goalNodesRun es goal vs).1 =
      vs.any (fun v => (Graph.neighborhood.outgoing.loop v es).isEmpty && decide (v.FORMULA=goal)) := by
  induction vs with
  | nil => rfl
  | cons v vs ih =>
    simp only [goalNodesRun,outgoing_result,List.any_cons]
    cases h : (Graph.neighborhood.outgoing.loop v es).isEmpty <;>
      by_cases eq : v.FORMULA=goal <;> simp [h,formula_result,ih,eq]

def terminalRun (goal : Formula) (d : Graph) := goalNodesRun d.EDGES goal d.NODES

theorem terminal_result (goal : Formula) (d : Graph) :
    (terminalRun goal d).1 = DLDS.hasGoal goal d := goalNodes_result _ _ _

theorem goalNodes_bound (es : List Deduction) (goal : Formula) (vs : List Vertex) (K : Nat)
    (hg : DLDS.Encoding.BitCost.Cost.formula goal ≤ K) (hn : ∀ v ∈ vs, DLDS.Encoding.BitCost.Cost.vertex v ≤ K)
    (he : ∀ e ∈ es, DLDS.Encoding.BitCost.Cost.vertex e.START ≤ K) :
    (goalNodesRun es goal vs).2 ≤ vs.length*(16+es.length*(8+64*K)+64*K)+8 := by
  induction vs with
  | nil => simp [goalNodesRun]
  | cons v vs ih =>
    have hv := hn v (by simp)
    have hf : DLDS.Encoding.BitCost.Cost.formula v.FORMULA ≤ K := by unfold DLDS.Encoding.BitCost.Cost.vertex at hv; omega
    have ho := outgoing_bound v es K hv he
    have hc := formula_bound v.FORMULA goal
    have ht := ih (fun x hx => hn x (by simp [hx]))
    simp only [goalNodesRun,List.length_cons]
    split
    · split <;> nlinarith
    · simp only [Bool.false_eq_true,if_false,Prod.fst,Prod.snd]
      nlinarith

theorem vertex_positive (v : Vertex) : 1 ≤ DLDS.Encoding.BitCost.Cost.vertex v := by unfold DLDS.Encoding.BitCost.Cost.vertex; omega
theorem deduction_positive (e : Deduction) : 1 ≤ DLDS.Encoding.BitCost.Cost.deduction e := by
  have := vertex_positive e.START; unfold DLDS.Encoding.BitCost.Cost.deduction; omega

theorem terminal_bound (goal : Formula) (d : Graph) :
    (terminalRun goal d).2 ≤ 160*(1+DLDS.Encoding.BitCost.Cost.graph d+DLDS.Encoding.BitCost.Cost.formula goal)^3 := by
  let K := DLDS.Encoding.BitCost.Cost.graph d+DLDS.Encoding.BitCost.Cost.formula goal
  have hn : ∀ v ∈ d.NODES, DLDS.Encoding.BitCost.Cost.vertex v ≤ K := by
    intro v hv; have := member_cost DLDS.Encoding.BitCost.Cost.vertex d.NODES v hv; dsimp [K,DLDS.Encoding.BitCost.Cost.graph]; omega
  have he : ∀ e ∈ d.EDGES, DLDS.Encoding.BitCost.Cost.vertex e.START ≤ K := by
    intro e he; have hc := member_cost DLDS.Encoding.BitCost.Cost.deduction d.EDGES e he
    have hs : DLDS.Encoding.BitCost.Cost.vertex e.START ≤ DLDS.Encoding.BitCost.Cost.deduction e := by unfold DLDS.Encoding.BitCost.Cost.deduction; omega
    dsimp [K,DLDS.Encoding.BitCost.Cost.graph]; omega
  have nl := list_count DLDS.Encoding.BitCost.Cost.vertex vertex_positive d.NODES
  have el := list_count DLDS.Encoding.BitCost.Cost.deduction deduction_positive d.EDGES
  have nle : d.NODES.length ≤ K := by dsimp [K,DLDS.Encoding.BitCost.Cost.graph,DLDS.Encoding.BitCost.Cost.list]; omega
  have ele : d.EDGES.length ≤ K := by dsimp [K,DLDS.Encoding.BitCost.Cost.graph,DLDS.Encoding.BitCost.Cost.list]; omega
  have h := goalNodes_bound d.EDGES goal d.NODES K (by dsimp [K]; omega) hn he
  have hb : d.NODES.length*(16+d.EDGES.length*(8+64*K)+64*K)+8 ≤
      K*(16+K*(8+64*K)+64*K)+8 := by gcongr
  rw [Nat.add_assoc]
  change (goalNodesRun d.EDGES goal d.NODES).2 ≤ 160*(1+K)^3
  apply h.trans (hb.trans _)
  nlinarith [Nat.zero_le K, Nat.zero_le (K^2), Nat.zero_le (K^3)]

end DLDS.Size.VerifyCost
