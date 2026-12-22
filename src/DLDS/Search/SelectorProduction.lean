import DLDS.Search.SelectorRegister
import DLDS.Search.CombinedOracle


namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Permitted DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
open DLDS.Search.ReadingSelectors
open DLDS.Flow.Routes (Route)

/-- The register tag for each of the three productions. -/
def productionTag : Production → Nat
  | .hyp _ => 1
  | .intro .. => 2
  | .elim .. => 3

/-- Extract the supplied route if its vertex is the requested premise. -/
def atPort {α : Type} (u : Vertex) : Option (Vertex × α) → List α
  | none => []
  | some (v,r) => if v = u then [r] else []

/-- The ordered child supplying each premise port of an authorized production. -/
def premises {α : Type} (p : Production) (left right : Option (Vertex × α)) (u : Vertex) : List α :=
  match p with
  | .hyp _ => []
  | .intro .. => atPort u left
  | .elim a _ _ => if u = a.port then atPort u left else atPort u right

/-- Applying a field transformation preserves the port and order of both premises. -/
theorem premises_map {α β : Type} (p : Production) (f : α → β) (l r : Option (Vertex × α)) (u) :
    premises p (l.map (Prod.map id f)) (r.map (Prod.map id f)) u = (premises p l r u).map f := by
  cases p <;> cases l <;> cases r <;> simp [premises,atPort] <;> split_ifs <;> simp_all

/-- Each input to a production belongs to one of the two supplied children. -/
theorem premises_mem {p : Production} {l r : Option (Vertex × Route)} {u a} (h : a ∈ premises p l r u) :
    (∃ v, l = some (v,a)) ∨ (∃ v, r = some (v,a)) := by
  cases p <;> cases l <;> cases r <;> simp_all [premises,atPort] <;> grind

/-- Authorized eliminations distinguish their two ports through the implication formula. -/
theorem elimination_ports {d v a b seeds} (auth : authorizedB d v (.elim a b seeds) = true) :
    a.port ≠ b.port := by
  simp only [authorizedB,Bool.and_eq_true,typedB,beq_iff_eq] at auth
  intro same
  have eq := auth.1.1
  rw [same] at eq
  have := congrArg sizeOf eq
  simp +arith at this

/-- One local semantic selection from the production evaluated on the two chosen premises. -/
def selectedRoute (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (tag i j : Nat) (l r : Option (Vertex × Route)) : Option (Vertex × Route) := do
  let (v,p) ← entryAt productionList d i
  if tag = productionTag p then
    (step (spec p) (premises p l r) v)[j]?.map (fun t => (v,t))
  else none

theorem selected_hyp (productionList d i j l r) :
    selectedRoute productionList d 1 i j l r = run productionList d (.hyp i j) := by
  cases he : entryAt productionList d i with
  | none => simp [selectedRoute,run,he]
  | some e => rcases e with ⟨v,p⟩; cases p <;> simp [selectedRoute,run,he,productionTag,DLDS.Flow.ProductionFlow.step,spec,List.getElem?_map,Option.map_map,Function.comp_def]

/-- An introduction selection uses just the left child, including failure of a required child. -/
theorem selected_intro (productionList d i j) (lp : Option Selector) (r : Option (Vertex × Route)) :
    selectedRoute productionList d 2 i j (lp.bind (run productionList d)) r =
      (lp.map (.intro i j)).bind (run productionList d) := by
  cases he : entryAt productionList d i with
  | none => cases lp <;> simp [selectedRoute,run,he]
  | some e =>
    obtain ⟨v,p⟩ := e
    cases p with
    | hyp | elim => cases lp <;> simp [selectedRoute,run,he,productionTag]
    | intro a u seeds =>
      cases lp with
      | none => simp [selectedRoute,he,productionTag,DLDS.Flow.ProductionFlow.step,spec,premises,atPort]
      | some child =>
        cases hc : run productionList d child with
        | none => simp [selectedRoute,run,he,hc,productionTag,DLDS.Flow.ProductionFlow.step,spec,premises,atPort]
        | some z =>
          obtain ⟨x,a'⟩ := z
          by_cases hx : x = u.port <;> cases ht : cross u a' <;>
            simp [selectedRoute,run,he,hc,productionTag,DLDS.Flow.ProductionFlow.step,spec,premises,atPort,hx,ht,List.getElem?_map,Option.map_map,Function.comp_def] <;> rw [Option.map_eq_bind] <;> rfl

/-- Elimination uses both ordered child results and the same continuation position as the selector. -/
theorem selected_elim (productionList d i j) (lp rp : Option Selector) :
    selectedRoute productionList d 3 i j (lp.bind (run productionList d)) (rp.bind (run productionList d)) =
      (do return Selector.elim i j (← lp) (← rp)).bind (run productionList d) := by
  cases he : entryAt productionList d i with
  | none => cases lp <;> cases rp <;> simp [selectedRoute,run,he]
  | some e =>
    obtain ⟨v,p⟩ := e
    cases p with
    | hyp | intro => cases lp <;> cases rp <;> simp [selectedRoute,run,he,productionTag]
    | elim a b seeds =>
      have diff := (elimination_ports (entryAt_eq.mp he).2).symm
      cases lp with
      | none => cases rp <;> simp [selectedRoute,he,productionTag,DLDS.Flow.ProductionFlow.step,spec,premises,atPort]
      | some p =>
        cases hl : run productionList d p with
        | none => cases rp <;> simp [selectedRoute,run,he,hl,productionTag,DLDS.Flow.ProductionFlow.step,spec,premises,atPort]
        | some left =>
          obtain ⟨x,rm⟩ := left
          cases rp with
          | none => by_cases hx : x = a.port <;> simp [selectedRoute,he,hl,productionTag,DLDS.Flow.ProductionFlow.step,spec,premises,atPort,diff,hx]
          | some q =>
            cases hr : run productionList d q with
            | none => by_cases hx : x = a.port <;> simp [selectedRoute,run,he,hl,hr,productionTag,DLDS.Flow.ProductionFlow.step,spec,premises,atPort,diff,hx]
            | some right =>
              obtain ⟨y,rn⟩ := right
              by_cases hx : x = a.port <;> by_cases hy : y = b.port <;>
                simp [selectedRoute,run,he,hl,hr,productionTag,DLDS.Flow.ProductionFlow.step,spec,premises,atPort,diff,hx,hy]
              cases ha : cross a rm <;> cases hb : cross b rn <;>
                simp [ha,hb,List.getElem?_map,Option.map_map,Function.comp_def] <;> split_ifs <;> simp_all <;> rw [Option.map_eq_bind] <;> rfl

/-- Install a materialized payload on one live input slot of a specialized production. -/
def payloadSlot {Q : Nat} (x : Fin Q → Bool) : RouteSlot 0 Q := ⟨.constant true,fun i => .constant (x i)⟩

def selectedPayload {F I : Nat} (basis : Fin F → Formula) (d : Graph) (v : Vertex)
    (p : Production) (l r : Option (Vertex × (Fin (1+(F+I)) → Bool))) (j : Nat) :=
  let slots := ruleRouteSlots basis d (fun u => (premises p l r u).map payloadSlot) v p
  (selected (slots.map fun e => e.value (fun _ => false)))[j]?

/-- The selected payload encodes exactly the requested route; every produced route fits the layout. -/
theorem selectedPayload_correct {F I : Nat} (basis : Fin F → Formula) (d : Graph) (v : Vertex) (p : Production)
    (l r : Option (Vertex × Route)) (j : Nat)
    (capacity : ([]::graphWords d).length ≤ 2^I) (support : ∃ i, basis i = v.FORMULA)
    (auth : authorizedB d v p = true)
    (fit : ∀ x t, l = some (x,t) ∨ r = some (x,t) → RouteFits basis (graphWords d) t) :
    let enc := routeBits (I := I) basis (graphWords d)
    let routes := step (spec p) (premises p l r) v
    selectedPayload basis d v p (l.map (Prod.map id enc)) (r.map (Prod.map id enc)) j =
      routes[j]?.map enc ∧ ∀ t ∈ routes, RouteFits basis (graphWords d) t := by
  let enc := routeBits (I := I) basis (graphWords d)
  have inputs (u) : Encodes basis (graphWords d) (fun _ => false)
      ((premises p (l.map (Prod.map id enc)) (r.map (Prod.map id enc)) u).map payloadSlot) (premises p l r u) := by
    rw [premises_map,List.map_map]
    have h : ∀ t ∈ premises p l r u, RouteFits basis (graphWords d) t := by
      intro t ht
      rcases premises_mem ht with ⟨x,hx⟩|⟨x,hx⟩
      · exact fit _ _ (.inl hx)
      · exact fit _ _ (.inr hx)
    generalize premises p l r u = ts at *
    induction ts with
    | nil => exact .nil
    | cons x xs ih =>
      exact .active rfl (h _ (by simp)) rfl (ih (fun t ht => h _ (by simp [ht])))
  have good := rule_correct basis d _ (premises p l r) v p _ capacity support (permitted_seeds d v p auth) inputs
  refine ⟨?_,good.fitting⟩
  exact (congrArg (fun xs => xs[j]?) good.bits).trans (List.getElem?_map ..)
  
end DLDS.Search.ReadingOracle

