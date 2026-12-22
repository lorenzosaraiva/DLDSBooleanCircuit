import DLDS.Flow.Routes.RouteFlow.EdgeDependencyCharacterization
import DLDS.NaturalDeduction.RoutePremises

 

open scoped Classical


open DLDS.Flow.Semantic

namespace DLDS.Flow.Semantic

open DLDS.Flow.Routes


def exhaustedConsumedTailAtB (d : Graph) (w : Vertex)
    (tail : ColourPath) : Bool :=
  !(Graph.neighborhood.outgoing w d).isEmpty && tail.isEmpty &&
    (edgeOfColour d w 0).isNone


def carrierAccountedAtB (d : Graph) (w u : Vertex) : Bool :=
  match w.FORMULA with
  | Formula.implication _ beta =>
      u.FORMULA == beta &&
        (flowAt d (stdFuel d) u).all fun bp =>
          (edgesBetween d u w).all fun edge =>
            match consume edge bp.2 with
            | none => true
            | some tail =>
                (flowAt d (stdFuel d) w).any fun result => result.2 == tail
  | _ => false

def cursorCarrierAccountedAtB (d : Graph) (w u : Vertex) : Bool :=
  match w.FORMULA with
  | Formula.implication _ beta =>
      u.FORMULA == beta &&
        (flowAt d (stdFuel d) u).all fun bp =>
          (edgesBetween d u w).all fun edge =>
            match consume edge bp.2 with
            | none => true
            | some tail =>
                exhaustedConsumedTailAtB d w tail ||
                  (flowAt d (stdFuel d) w).any fun result => result.2 == tail
  | _ => false


def cursorFlowContinuationClosureB (d : Graph) : Bool :=
  d.NODES.all fun w =>
    match elimPairsAt d w with
    | [] => true
    | pairs =>
        (predsOf d w).all (fun u =>
          elimPremiseAtB d w u || cursorCarrierAccountedAtB d w u) &&
        pairs.all fun (major, minor) =>
          ((flowAt d (stdFuel d) minor).all fun route =>
            (edgesBetween d minor w).all fun edge =>
              match consume edge route.2 with
              | none => true
              | some tail => exhaustedConsumedTailAtB d w tail ||
                  (flowAt d (stdFuel d) major).any fun partner =>
                    (edgesBetween d major w).any fun other =>
                      consume other partner.2 == some tail) &&
          ((flowAt d (stdFuel d) major).all fun route =>
            (edgesBetween d major w).all fun edge =>
              match consume edge route.2 with
              | none => true
              | some tail => exhaustedConsumedTailAtB d w tail ||
                  (flowAt d (stdFuel d) minor).any fun partner =>
                    (edgesBetween d minor w).any fun other =>
                      consume other partner.2 == some tail)


def nodeElimShapeB (d : Graph) (v : Vertex) : Bool :=
  !v.HYPOTHESIS && !(predsOf d v).isEmpty &&
    (match elimPairsAt d v with | [_] => true | _ => false)

def nodeElimShapeWideB (d : Graph) (v : Vertex) : Bool :=
  !v.HYPOTHESIS && !(predsOf d v).isEmpty && !(elimPairsAt d v).isEmpty

def nodeIntroShapeB (d : Graph) (v : Vertex) : Bool :=
  !v.HYPOTHESIS &&
    (match Graph.neighborhood.incoming v d, v.FORMULA with
     | [p], Formula.implication _ β =>
         decide (p.START.FORMULA = β) && (elimPairsAt d v).isEmpty
     | _, _ => false)


lemma countAbove_lt_length (d : Graph) {v : Vertex} (hv : v ∈ d.NODES) :
    countAbove d v < d.NODES.length := by
  have h := filter_length_lt_of_mem d.NODES
    (p := fun u => decide (v.LEVEL < u.LEVEL)) (q := fun _ => true)
    (fun _ _ _ => rfl) v hv rfl (by simp)
  unfold countAbove
  simpa using h


lemma predsOf_has_edge {d : Graph} {v u : Vertex} (h : u ∈ predsOf d v) :
    ∃ e ∈ Graph.neighborhood.incoming v d, e.START = u := by
  rw [predsOf_eq, List.mem_eraseDups, List.mem_map] at h
  obtain ⟨e, he, hst⟩ := h
  exact ⟨e, he, hst⟩

lemma mem_predsOf_mem_nodes {d : Graph} (hstruct : structuralValid d)
    {v u : Vertex} (h : u ∈ predsOf d v) : u ∈ d.NODES := by
  obtain ⟨e, he, hst⟩ := predsOf_has_edge h
  have heE : e ∈ d.EDGES := mem_incoming_mem_edges v d he
  rw [← hst]; exact (hstruct.2.1 e heE).1


lemma mem_preds_of_mem_elimPairsAt {d : Graph} {v M S : Vertex}
    (hmem : (M, S) ∈ elimPairsAt d v) :
    M ∈ predsOf d v ∧ S ∈ predsOf d v := by
  unfold elimPairsAt at hmem
  rw [List.mem_flatMap] at hmem
  obtain ⟨major, hmaj, hmem⟩ := hmem
  rw [List.mem_filterMap] at hmem
  obtain ⟨minor, hmin, hcond⟩ := hmem
  by_cases hc : major.FORMULA = Formula.implication minor.FORMULA v.FORMULA
  · rw [if_pos hc] at hcond
    rw [Option.some_inj, Prod.mk.injEq] at hcond
    obtain ⟨hM, hS⟩ := hcond
    exact ⟨hM ▸ hmaj, hS ▸ hmin⟩
  · rw [if_neg hc] at hcond; exact absurd hcond (by simp)


lemma mem_edgesBetween_of {d : Graph} {u w : Vertex} {e : Deduction}
    (he : e ∈ d.EDGES) (hs : e.START = u) (hw : e.END = w) :
    e ∈ edgesBetween d u w := by
  unfold edgesBetween
  rw [List.mem_filter]
  exact ⟨he, by simp [hs, hw]⟩


end DLDS.Flow.Semantic
