import DLDS.Search.Circuit.CombinedPrograms.RowWeights
import DLDS.Search.Circuit.Permitted.Selection

namespace DLDS.Search.Circuit.Shared.InstructionWeight
variable (w : InstructionWeight)
open DLDS.Search.Circuit.Permitted

/-- Exact work of emitting two lists and comparing their first-occurrence flags in order. -/
def comparison (width left right : Nat) :=
  pairs left*w.suppression width + (right+1+left)*w.constant true +
  (triangle right+triangle left)*(w.conj+w.neg) + left*right*w.cell width

theorem assembly_total {n F I : Nat} (basis : Fin F → Formula) (d : Graph)
    (rows : DLDS.Flow.ProductionRows.ProductionEntries)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (v : Vertex) (code : Store) :
    w.total n (assembly basis d rows inputs v code).2 =
      w.total n code + ((rawRouteSlots basis d rows inputs v).map w.slotWeight).sum +
      ((inputs v).map w.slotWeight).sum + w.comparison (1+(F+I))
        (rawRouteSlots basis d rows inputs v).length (inputs v).length := by
  let rs := rawRouteSlots basis d rows inputs v
  let raw := routeSlots n rs code
  let produced := firstFlags n raw.1.length raw.1 raw.2
  let own := routeSlots n (inputs v) produced.2
  have rr := routeSlots_correct n rs code (by omega) (fun _ => false)
  have pr := firstFlags_correct n raw.1.length raw.1 raw.2 (fun _ => false) rr.2.1
  have ow := routeSlots_correct n (inputs v) produced.2 (by omega) (fun _ => false)
  have ord := ordered_total w n produced.1 own.1 own.2 (Bounded.weaken pr.2.1 (Nat.add_le_add_left ow.1.size_le n)) ow.2.1
  have f := flags_total w n raw.1.length raw.1 raw.2 rr.2.1 (Nat.le_refl _)
  have ro := slots_total w n rs code (by omega)
  have so := slots_total w n (inputs v) produced.2 (by omega)
  change w.total n raw.2 = _ at ro
  change w.total n own.2 = _ at so
  change w.total n produced.2 = _ at f
  have lraw : raw.1.length = rs.length := routeSlots_length .. 
  have lprod : produced.1.length = raw.1.length := firstFlags_length ..
  have lown : own.1.length = (inputs v).length := routeSlots_length ..
  change w.total n (ordered n produced.1 own.1 own.2).2 = _
  rw [ord,so,f,ro,lprod,lraw,lown]
  dsimp only [rs,comparison]
  omega

open DLDS.Search.Circuit.Permitted

/-- Increment in the instruction weight of a component for every initial store. -/
def Weighs {n} (c : Component n) (x : Nat) := ∀ code, w.total n (c.build code).2 = w.total n code + x

theorem ofExpr_weighs {n} (e : Expr n) : w.Weighs (Component.ofExpr e) (w.expressionWeight e) :=
  fun code => expression_total w n e code (by omega)

theorem not_weighs {n} {c : Component n} {x} (hx : w.Weighs c x) : w.Weighs c.not (x+w.neg) := by
  intro code
  simp only [Component.not,expression_total w _ _ _ (Nat.le_refl _),expressionWeight,hx code]
  omega

theorem and_weighs {n} {c d : Component n} {x y} (hx : w.Weighs c x) (hy : w.Weighs d y) :
    w.Weighs (c.and d) (x+y+w.conj) := by
  intro code
  simp only [Component.and,Component.combine,expression_total w _ _ _ (Nat.le_refl _),expressionWeight,hy (c.build code).2,hx code]
  omega

theorem or_weighs {n} {c d : Component n} {x y} (hx : w.Weighs c x) (hy : w.Weighs d y) :
    w.Weighs (c.or d) (x+y+w.conj+3*w.neg) := by
  intro code
  simp only [Component.or,Component.combine,expression_total w _ _ _ (Nat.le_refl _),disj_total,expressionWeight,hy (c.build code).2,hx code]
  omega

theorem any_weighs {n} {cs : List (Component n)} {xs : List Nat} (h : List.Forall₂ w.Weighs cs xs) :
    w.Weighs (Component.any cs) (w.constant false + xs.sum + xs.length*(w.conj+3*w.neg)) := by
  induction h with
  | nil => simpa [Component.any,expressionWeight] using ofExpr_weighs w (.constant false : Expr n)
  | cons h hs ih =>
    convert or_weighs w h ih using 1
    simp [Nat.add_mul]
    ring

def selection {n m} (wires : Fin m → Fin n) (xs : List Nat) :=
  w.constant false + (List.ofFn (fun i : Fin xs.length => w.expressionWeight (selector wires i.val) + xs[i] + w.conj)).sum +
    xs.length*(w.conj+3*w.neg)

theorem selection_weighs {n m} (wires : Fin m → Fin n) (cs : List (Component n)) (xs : List Nat)
    (h : List.Forall₂ w.Weighs cs xs) : w.Weighs (selectComponent wires cs) (w.selection wires xs) := by
  have eq := h.length_eq
  unfold selectComponent selection
  have hget (i : Fin cs.length) : w.Weighs cs[i] (xs.get (i.cast eq)) :=
    h.get i.isLt _
  let ys := List.ofFn fun i : Fin cs.length => w.expressionWeight (selector wires i.val) + (xs.get (i.cast eq)) + w.conj
  have hp : List.Forall₂ w.Weighs (List.ofFn fun i : Fin cs.length => (Component.ofExpr (selector wires i.val)).and cs[i]) ys := by
    apply List.forall₂_of_length_eq_of_get (by simp [ys])
    intro i h1 h2
    simp only [ys,List.get_eq_getElem,List.getElem_ofFn]
    exact and_weighs w (ofExpr_weighs w (selector wires i)) (hget _)
  have e : ys = List.ofFn (fun i : Fin xs.length => w.expressionWeight (selector wires i.val) + xs[i] + w.conj) := by
    apply List.ext_getElem <;> simp [ys,eq]
  simpa only [e,List.length_ofFn] using any_weighs w hp

end DLDS.Search.Circuit.Shared.InstructionWeight
