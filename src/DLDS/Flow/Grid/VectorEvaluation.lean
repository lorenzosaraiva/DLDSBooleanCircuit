import DLDS.Flow.Grid.TokenRouting

 

open scoped Classical

namespace DLDS.Flow.Semantic


/-- Evaluate entire layer using evaluate_node. -/
def evaluate_layer {n : Nat}
  (layer : GridLayer n)
  (tokens : List (Token n))
  : (List (List.Vector Bool n)) × Bool :=

  let results := layer.nodes.zipIdx.map fun (cnode, col_idx) =>
    let tokens_here := tokens.filter (·.current_column = col_idx)
    let node_incoming := layer.incoming[col_idx]!
    evaluate_node cnode node_incoming tokens_here

  let outputs := results.map Prod.fst
  let errors := results.map Prod.snd
  let any_error := errors.any id

  (outputs, any_error)


/-- Recursive circuit evaluation -. -/
def eval_from_level {n : Nat}
  (paths : PathInput)
  (level : Nat)
  (tokens : List (Token n))
  (remaining_layers : List (GridLayer n))
  (accumulated_error : Bool)
  (num_levels : Nat)
  : (List (List.Vector Bool n)) × Bool :=
  match remaining_layers with
  | [] =>
      let final_outputs := (List.range n).map fun _ => List.Vector.replicate n false
      (final_outputs, accumulated_error)
  | layer :: rest =>
      let (outputs, layer_error) := evaluate_layer layer tokens
      match rest with
      | [] =>
          (outputs, accumulated_error || layer_error)
      | _ =>
          let updated_tokens := propagate_tokens tokens paths level num_levels outputs
          eval_from_level paths (level - 1) updated_tokens rest (accumulated_error || layer_error) num_levels

/-- Extract the evaluation result. -/
def get_eval_result {n : Nat}
  (layers : List (GridLayer n))
  (initial_vectors : List (List.Vector Bool n))
  (paths : PathInput) : (List (List.Vector Bool n)) × Bool :=
  let num_levels := layers.length
  let initial_tokens := initialize_tokens initial_vectors num_levels
  eval_from_level paths (num_levels - 1) initial_tokens layers false num_levels


end DLDS.Flow.Semantic
