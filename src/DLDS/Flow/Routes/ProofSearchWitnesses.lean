import DLDS.Graph.DLDS
import DLDS.Flow.Grid.VectorEvaluation

 

open DLDS.Flow.Semantic

namespace DLDS.ProofSearch.GridSearch.InstructionAlphabet


/-- Builds a grid layer by constructing one node per formula and its incoming wiring map. -/
def layerFor (fs : List Formula) : GridLayer fs.length :=
  { nodes := fs.map (nodeForFormula fs)
    incoming := buildIncomingMap fs }

def gridFor (fs : List Formula) (transitions : Nat) :
    List (GridLayer fs.length) :=
  List.replicate (transitions + 1) (layerFor fs)

/-- Builds one Boolean vector per formula position, with a true bit at that position alone. -/
def initialVectorsFor (fs : List Formula) :
    List (List.Vector Bool fs.length) :=
  List.range fs.length |>.map fun i =>
    ⟨List.range fs.length |>.map (fun j => decide (j = i)), by simp⟩

def goalColumnFor (fs : List Formula) (goal : Formula) : Nat :=
  fs.idxOf goal


/-- Initializes tokens from the formula vectors, evaluates each layer that has a successor, and propagates the tokens to that successor under the supplied path input. -/
def tokensAtFinal {n : Nat} (layers : List (GridLayer n))
    (initialVectors : List (List.Vector Bool n)) (P : PathInput) :
    List (Token n) :=
  let numLevels := layers.length
  go P numLevels (numLevels - 1)
    (initialize_tokens initialVectors numLevels) layers
where
  go {n : Nat} (P : PathInput) (numLevels : Nat) :
      Nat → List (Token n) → List (GridLayer n) → List (Token n)
    | _, tokens, [] => tokens
    | _, tokens, [_] => tokens
    | level, tokens, current :: nextLayer :: tail =>
        let outputs := (evaluate_layer current tokens).1
        let next := propagate_tokens tokens P level numLevels outputs
        go P numLevels (level - 1) next (nextLayer :: tail)

def goalProducedB {n : Nat} (layers : List (GridLayer n))
    (initialVectors : List (List.Vector Bool n)) (P : PathInput)
    (goalColumn : Nat) : Bool :=
  match layers.getLast? with
  | none => false
  | some finalLayer =>
      match finalLayer.nodes[goalColumn]?, finalLayer.incoming[goalColumn]? with
      | some goalNode, some incoming =>
          let arrivals :=
            (tokensAtFinal layers initialVectors P).filter
              (·.current_column = goalColumn)
          !arrivals.isEmpty &&
            !nodeError goalNode incoming arrivals &&
            (selectedRuleIndex? incoming arrivals).isSome
      | _, _ => false

/-- The alphabet parameter preserves the uniform proof-search interface. -/
def markedBFor (fs : List Formula) (goal : Formula) (_alphabet : List (Nat × Nat))
    (transitions : Nat) (P : PathInput) : Bool :=
  let layers := gridFor fs transitions
  let iv := initialVectorsFor fs
  let g := goalColumnFor fs goal
  let result := get_eval_result layers iv P
  let discharged :=
    match result.1[g]? with
    | none => false
    | some v => v.toList.all (· = false)
  goalProducedB layers iv P g && !result.2 && discharged


def alphabetFor (fs : List Formula) : List (Nat × Nat) :=
  (0, 0) :: (buildIncomingMap fs).zipIdx.flatMap fun (incoming, target) =>
    (target + 1, 0) ::
      (List.range (flattenIncoming incoming).length).map fun i =>
        (target + 1, i + 1)


end DLDS.ProofSearch.GridSearch.InstructionAlphabet
