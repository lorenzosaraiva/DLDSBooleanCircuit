import DLDS.Search.StructuredReadingCell

namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Permitted DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
open DLDS.Search.ReadingSelectors

def seedVertex : Vertex := .node 0 0 (.atom "A") true false []
def seedGraph : Graph := .dlds [seedVertex] [] [.path seedVertex seedVertex [1]]
def seedAt (b : Bool) : Seed Vertex := if b then .addressed seedVertex [1] else .plain

/-- The table has one hypothesis production whose seed at position i records the bit f i. -/
def bitSeedProductions {n : Nat} (f : Fin n → Bool) : _root_.DLDS.Flow.ProductionList :=
  [(seedVertex, .hyp (List.ofFn fun i => seedAt (f i)))]

theorem bitSeedProductions_authorized {n} (f : Fin n → Bool) :
    authorizedB seedGraph seedVertex (.hyp (List.ofFn fun i => seedAt (f i))) = true := by
  simp only [authorizedB,typedB,show seedVertex.HYPOTHESIS = true by rfl, Rule.inputs,List.all_nil,
    Bool.true_and,Rule.seeds,List.all_eq_true,List.mem_ofFn]
  rintro _ ⟨i,rfl⟩; cases hi : f i <;> simp [seedAt,seedBoundB,seedGraph,Graph.PATHS]

private theorem selected_bits {n} (f : Fin n → Bool) (l r) (i : Fin n) :
    selectedPayload (I:=1) (fun _ : Fin 1 => seedVertex.FORMULA) seedGraph seedVertex
      (.hyp (List.ofFn fun j => seedAt (f j))) l r i =
    some (routeBits (I:=1) (fun _ : Fin 1 => seedVertex.FORMULA) (graphWords seedGraph)
      (DLDS.Flow.normalizeDep [seedVertex.FORMULA],(seedAt (f i)).word)) := by
  let route := fun j : Fin n => routeBits (I:=1) (fun _ : Fin 1 => seedVertex.FORMULA) (graphWords seedGraph)
      (DLDS.Flow.normalizeDep [seedVertex.FORMULA],(seedAt (f j)).word)
  change (selected (((List.ofFn fun j => seedAt (f j)).map _).map _))[i.val]? = some (route i)
  simp only [selected,List.filterMap_map,List.map_map,Function.comp_def,RouteSlot.value,constantRouteSlot,Expr.value]
  change ((List.ofFn fun j => seedAt (f j)).filterMap (fun s => some (routeBits (I:=1) (fun _ : Fin 1 => seedVertex.FORMULA) (graphWords seedGraph)
      (DLDS.Flow.normalizeDep [seedVertex.FORMULA],s.word))))[i.val]? = _
  simp [i.isLt,route]

/-- Even with one entry, one formula bit and one residual bit, the selected residual can encode any Boolean table on w input bits. -/
theorem hypothesis_seed_lookup (w : Nat) (f : Fin (2^w) → Bool) (i : Fin (2^w)) (l r : Fin (resultWidth 1 1 w) → Bool) :
    productionBits (I:=1) (fun _ : Fin 1 => seedVertex.FORMULA) seedGraph (bitSeedProductions f) w 1 0 i l r
       (((residualOffset 1 (0 : Fin 1)).natAdd w).succ.succ) = f i := by
  unfold productionBits
  rw [show entryAt (bitSeedProductions f) seedGraph 0 = some (seedVertex,.hyp (List.ofFn fun j => seedAt (f j))) by
        simpa [bitSeedProductions,entryAt,bitSeedProductions_authorized f]]
  simp only [bind,Option.bind,productionTag,if_true,selected_bits,pure,Option.pure_def,resultBits,Fin.cases_succ,Fin.addCases_right]
  cases b : f i <;> rfl


/-- A finite collection representing all seed-index output functions must contain at least one element per Boolean function. -/
theorem seed_lookup_count {w : Nat} {α : Type} [Fintype α] (readBit : α → Fin (2^w) → Bool)
    (complete : ∀ f : Fin (2^w) → Bool, ∃ a, ∀ i,
      readBit a i = productionBits (I:=1) (fun _ : Fin 1 => seedVertex.FORMULA) seedGraph (bitSeedProductions f) w 1 0 i
        (fun _ => false) (fun _ => false) (((residualOffset 1 (0 : Fin 1)).natAdd w).succ.succ)) :
    2^(2^w) ≤ Fintype.card α := by
  have surj : Function.Surjective readBit := by
    intro f; obtain ⟨a,h⟩ := complete f
    exact ⟨a,funext fun i => (h i).trans (hypothesis_seed_lookup ..)⟩
  simpa [Fintype.card_fun] using Fintype.card_le_of_surjective readBit surj


end DLDS.Search.ReadingOracle
