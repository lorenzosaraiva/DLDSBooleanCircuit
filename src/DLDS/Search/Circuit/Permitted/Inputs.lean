import DLDS.Search.Circuit.Production.Input

 

section
open DLDS.Flow.Routes DLDS.Flow.Certificate
namespace DLDS.Search.Circuit.Permitted
set_option maxHeartbeats 4000000

def lookupRouteSlots {n width : Nat} (rows : List (Vertex × List (RouteSlot n width)))
    (v : Vertex) : List (RouteSlot n width) :=
  ((rows.find? fun p => p.1 == v).map Prod.snd).getD []

theorem lookup_correct {n F I : Nat} (basis : Fin F → Formula) (words : List ColourPath)
    (state : Bits) (rows : List (Vertex × List (RouteSlot n (1+(F+I)))))
    (profiles : _root_.DLDS.Flow.Routes.Rows)
    (related : List.Forall₂ (fun a b => a.1 = b.1 ∧ Encodes basis words state a.2 b.2) rows profiles)
    (v : Vertex) : Encodes basis words state (lookupRouteSlots rows v) (DLDS.Flow.Kernel.lookup profiles v) := by
  induction related with
  | nil => exact .nil
  | @cons a b as bs head tail ih =>
    rcases head with ⟨key,h⟩
    by_cases same : a.1 == v
    · simpa [lookupRouteSlots,DLDS.Flow.Kernel.lookup,_root_.DLDS.Flow.Routes.Rows.lookup?,List.find?,same,← key] using h
    · simpa [lookupRouteSlots,DLDS.Flow.Kernel.lookup,_root_.DLDS.Flow.Routes.Rows.lookup?,List.find?,same,← key] using ih

def rowBank (keys : List Vertex) (R F I : Nat) :=
  List.ofFn fun i : Fin keys.length => (keys[i],profileRouteSlots keys.length R F I i)

def certificate (graph : Graph) (keys : List Vertex) (profiles : Fin keys.length → List _root_.DLDS.Flow.Routes.Route) : _root_.DLDS.Flow.Certificate :=
  ⟨graph,List.ofFn fun i => (keys[i],profiles i)⟩

def encodeRows {F : Nat} (keys : List Vertex) (R I : Nat) (basis : Fin F → Formula)
    (words : List ColourPath) (profiles : Fin keys.length → List _root_.DLDS.Flow.Routes.Route)
    (fits : ∀ i, ProfileFits R I basis words (profiles i)) : Bits :=
  matrixState fun i => encodeProfile R I basis words (profiles i) (fits i).1

theorem rowBank_correct {F : Nat} (graph : Graph) (keys : List Vertex) (R I : Nat)
    (basis : Fin F → Formula) (words : List ColourPath) (profiles : Fin keys.length → List _root_.DLDS.Flow.Routes.Route)
    (fits : ∀ i, ProfileFits R I basis words (profiles i)) (v : Vertex) :
    Encodes basis words (encodeRows keys R I basis words profiles fits)
      (lookupRouteSlots (rowBank keys R F I) v) (_root_.DLDS.Flow.Certificate.row (certificate graph keys profiles) v) := by
  apply lookup_correct
  unfold rowBank certificate
  apply List.forall₂_of_length_eq_of_get (by simp)
  intro index hi hj
  simp only [List.get_eq_getElem,List.getElem_ofFn]
  let i : Fin keys.length := ⟨index,by simpa using hi⟩
  refine ⟨True.intro,?_⟩
  apply (encoded_slots R basis words (profiles i) (fits i) _).congr_values _
  exact
    (profileRouteSlots_values (fun j => encodeProfile R I basis words (profiles j) (fits j).1) i).symm

theorem certificate_keys (graph : Graph) (keys : List Vertex) (profiles : Fin keys.length → List _root_.DLDS.Flow.Routes.Route) :
    (certificate graph keys profiles).rows.map Prod.fst = keys := by
  simpa only [certificate,List.map_ofFn,Function.comp_def] using List.ofFn_get keys

/-- Tests that some route slot is live and that every live slot has all dependency and residual bits cleared. -/
def rootExpr {n F I : Nat} (entries : List (RouteSlot n (1+(F+I)))) : Expr n :=
  .conj (Expr.any (entries.map RouteSlot.live))
    (Expr.all (entries.map fun e => Expr.disj (.neg e.live)
      (.conj (Expr.all ((List.finRange F).map fun i => .neg (e.payload (dependencyOffset I i))))
        (Expr.all ((List.finRange I).map fun i => .neg (e.payload (residualOffset F i)))))))

theorem rootExpr_correct {n F I : Nat} (basis : Fin F → Formula) (words : List ColourPath)
    (entries : List (RouteSlot n (1+(F+I)))) (routes : List _root_.DLDS.Flow.Routes.Route) (state : Bits)
    (encoded : Encodes basis words state entries routes) (capacity : ([]::words).length ≤ 2^I) :
    (rootExpr entries).value state = profileCheck routes := by
  have live : (entries.map fun e => e.live.value state).any id = !routes.isEmpty := by
    induction encoded with
    | nil => rfl
    | @inactive e es rs he tail ih => simpa [he] using ih
    | @active e es r rs he fit payload tail ih => simp [he]
  have safe : (entries.map fun e => !e.live.value state ||
      ((List.finRange F).all fun i => !(e.payload (dependencyOffset I i)).value state) &&
      ((List.finRange I).all fun i => !(e.payload (residualOffset F i)).value state)).all id =
      routes.all (fun r => r.1.isEmpty && r.2.isEmpty) := by
    clear live
    induction encoded with
    | nil => rfl
    | @inactive e es rs he tail ih => simpa [he] using ih
    | @active e es r rs he fit payload tail ih =>
      simp only [List.map_cons,List.all_cons,Bool.not_eq_true',he,Bool.not_true,Bool.false_or]
      rw [ih]
      have dep (i : Fin F) := congrFun payload (dependencyOffset I i)
      have word (i : Fin I) := congrFun payload (residualOffset F i)
      simp only [routeBits,Slot.bit,dependencyOffset,residualOffset,Fin.addCases_left,
        Fin.addCases_right,encodeRoute] at dep word
      simp only [dependencyOffset,residualOffset,dep,word,id_eq]
      rw [mask_zero_encode basis r.1 fit.2.1,residual_zero_encode words r.2 fit.2.2 capacity]
  simpa only [rootExpr,Expr.value,Expr.value_any,Expr.value_all,Expr.value_disj,
    List.map_map,Function.comp_def,profileCheck,List.any_map,List.all_map] using congrArg₂ Bool.and live safe

end DLDS.Search.Circuit.Permitted

end
section
open DLDS.Flow.Routes DLDS.Flow.Certificate
namespace DLDS.Search.Circuit.Permitted
set_option maxHeartbeats 4000000

def widthFor (count : Nat) := Nat.log 2 count + 1


end DLDS.Search.Circuit.Permitted

end
section
namespace DLDS.Search.Circuit.Permitted

def relocate {n m : Nat} (f : Fin n → Fin m) : Expr n → Expr m
  | .bit i => .bit (f i)
  | .constant b => .constant b
  | .neg e => .neg (relocate f e)
  | .conj a b => .conj (relocate f a) (relocate f b)

theorem relocate_value {n m : Nat} (f : Fin n → Fin m) (e : Expr n) (state source : Bits)
    (agrees : ∀ i, state (f i) = source i) : (relocate f e).value state = e.value source := by
  induction e with
  | bit i => exact agrees i
  | constant b => rfl
  | neg e ih => simp only [relocate,Expr.value,ih]
  | conj a b ha hb => simp only [relocate,Expr.value,ha,hb]

def relocateRouteSlot {n m w : Nat} (f : Fin n → Fin m) (e : RouteSlot n w) : RouteSlot m w :=
  ⟨relocate f e.live,fun i => relocate f (e.payload i)⟩

theorem relocate_encodes {n m F I : Nat} (f : Fin n → Fin m) (basis : Fin F → Formula)
    (words : List DLDS.Flow.Routes.ColourPath) (state source : Bits)
    (agrees : ∀ i, state (f i) = source i)
    (entries : List (RouteSlot n (1+(F+I)))) (routes : List _root_.DLDS.Flow.Routes.Route)
    (encoded : Encodes basis words source entries routes) :
    Encodes basis words state (entries.map (relocateRouteSlot f)) routes := by
  induction encoded with
  | nil => exact .nil
  | @inactive e es rs inactive tail ih =>
    exact .inactive (by simpa only [relocateRouteSlot,relocate_value f _ state source agrees] using inactive) ih
  | @active e es r rs live fit payload tail ih =>
    apply Encodes.active (by simpa only [relocateRouteSlot,relocate_value f _ state source agrees] using live) fit _ ih
    funext i
    exact (relocate_value f (e.payload i) state source agrees).trans (congrFun payload i)

end DLDS.Search.Circuit.Permitted

end
