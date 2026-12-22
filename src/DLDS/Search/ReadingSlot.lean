import DLDS.Search.ReadingOracle

namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Permitted DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
open DLDS.Flow.Routes

private theorem pack_eval {n F I} (a : Expr n) (m : Fin F → Expr n) (r : Fin I → Expr n) (s : DLDS.Search.Circuit.Bits) :
    (packRouteSlot a m r).value s =
    (a.value s, Fin.addCases (fun _ => true) (Fin.addCases (fun i => (m i).value s) (fun i => (r i).value s))) := by
  apply Prod.ext
  · rfl
  funext j
  refine Fin.addCases (fun i => ?_) (fun k => Fin.addCases (fun i => ?_) (fun i => ?_) k) j <;>
    simp [RouteSlot.value,packRouteSlot,Expr.value]

private theorem op_congr {n m F I} (basis : Fin F → Formula) (d : Graph) (e : Deduction)
    (a : RouteSlot n (1+(F+I))) (b : RouteSlot m (1+(F+I))) (s t : DLDS.Search.Circuit.Bits) (eq : a.value s=b.value t) :
    (dependencyGuard basis (routeSlotMask a) e).value s = (dependencyGuard basis (routeSlotMask b) e).value t ∧
    (consumeValid (routeSlotResidual a) (graphWords d) e).value s = (consumeValid (routeSlotResidual b) (graphWords d) e).value t ∧
    ∀ i, (consumeBit (routeSlotResidual a) (graphWords d) e i).value s = (consumeBit (routeSlotResidual b) (graphWords d) e i).value t := by
  have hh := congrArg Prod.snd eq
  change (fun i => (a.payload i).value s) = (fun i => (b.payload i).value t) at hh
  have hb := congrFun hh
  have present (f) : (formulaPresent basis (routeSlotMask a) f).value s =
      (formulaPresent basis (routeSlotMask b) f).value t := by
    simp only [formulaPresent,Expr.value_any,List.any_map,Function.comp_def,routeSlotMask]
    congr 1; funext i; split <;> simp [hb,Expr.value]
  constructor
  · unfold dependencyGuard
    split
    · rfl
    · simp only [Expr.value, Expr.value_all,List.all_map,Function.comp_def,present,routeSlotMask]
      congr 2; funext i; split <;> simp [hb,Expr.value]
  · simp only [consumeValid,consumeBit,indexedLookup,lookupBit_value,routeSlotResidual,hb,and_self,implies_true] <;> exact ⟨rfl,fun _ => rfl⟩

theorem slots_congr {n m F I} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production)
    (x : Vertex → List (RouteSlot n (1+(F+I)))) (y : Vertex → List (RouteSlot m (1+(F+I))))
    (s t : DLDS.Search.Circuit.Bits) (eq : ∀ u, List.Forall₂ (fun a b => a.value s=b.value t) (x u) (y u)) :
    (ruleRouteSlots basis d x v p).map (fun e => e.value s) = (ruleRouteSlots basis d y v p).map (fun e => e.value t) := by
  have cont (a : RouteSlot n (1+(F+I))) (b : RouteSlot m (1+(F+I))) (h : a.value s=b.value t)
      (z : Bool) (seeds : List (Seed Vertex)) :
      (continueRouteSlots basis d z seeds a).map (fun e => e.value s) =
      (continueRouteSlots basis d z seeds b).map (fun e => e.value t) := by
    have live := congrArg Prod.fst h
    have hb := congrFun (congrArg Prod.snd h)
    change a.live.value s=b.live.value t at live
    change ∀ j, (a.payload j).value s=(b.payload j).value t at hb
    simp only [continueRouteSlots,List.map_cons,List.map_map,h,List.cons.injEq,true_and]
    apply List.map_congr_left; intro seed _
    simp only [Function.comp_apply,resumeRouteSlot,pack_eval,Expr.value,fieldEqual_value,routeSlotMask,routeSlotResidual,hb,live] <;> rfl
  have mapFlat {α β γ} (f : α → List γ) (g : β → List γ) {xs ys} (q : List.Forall₂ (fun a b => f a=g b) xs ys) :
      xs.flatMap f = ys.flatMap g := by induction q with | nil => rfl | cons _ _ ih => simp_all
  cases p with
  | hyp ss => simp only [ruleRouteSlots,List.map_map]; rfl
  | intro f u seeds =>
    simp only [ruleRouteSlots,List.map_flatMap]
    apply mapFlat; apply (eq u.port).imp; intro a b h; apply cont
    have live := congrArg Prod.fst h; have hb := congrFun (congrArg Prod.snd h)
    change a.live.value s=b.live.value t at live
    change ∀ j, (a.payload j).value s=(b.payload j).value t at hb
    obtain ⟨guard,cross,words⟩ := op_congr basis d (u.edge id v) a b s t h
    simp only [unaryRouteSlot,pack_eval,Expr.value,guard,cross,words,live,maskClear_value,routeSlotMask,hb]
  | elim major minor seeds =>
    simp only [ruleRouteSlots,List.map_flatMap]
    apply mapFlat; apply (eq major.port).imp; intro a b h
    apply mapFlat; apply (eq minor.port).imp; intro c e he; apply cont
    have live := congrArg Prod.fst h; have liv := congrArg Prod.fst he
    have hb := congrFun (congrArg Prod.snd h); have hc := congrFun (congrArg Prod.snd he)
    change a.live.value s=b.live.value t at live
    change c.live.value s=e.live.value t at liv
    change ∀ j, (a.payload j).value s=(b.payload j).value t at hb
    change ∀ j, (c.payload j).value s=(e.payload j).value t at hc
    obtain ⟨g1,x1,w1⟩ := op_congr basis d (major.edge id v) a b s t h
    obtain ⟨g2,x2,w2⟩ := op_congr basis d (minor.edge id v) c e s t he
    simp only [binaryRouteSlot,pack_eval,Expr.value_all,List.all_cons,List.all_nil,binaryAgreement,
      fieldEqual_value,mergeMasks_value,routeSlotMask,live,liv,g1,g2,x1,x2,w1,w2,hb,hc]
end DLDS.Search.ReadingOracle
