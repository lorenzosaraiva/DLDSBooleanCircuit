import DLDS.Graph.Boolean

 

open scoped Classical

namespace DLDS.Flow.Semantic


structure Token (n : Nat) where
  origin_column : Nat
  source_column : Nat
  current_level : Nat
  current_column : Nat
  /-- Dependency bitstring `b⃗` carried by this token, in the formula-column basis. -/
  dep_vector : List.Vector Bool n
  input_label : Nat                                                                          
  deriving Inhabited


/-- Wiring specification for a single rule: list of (source_column, edge_id) pairs. -/
abbrev RuleIncoming := List (Nat × Nat)

/-- Wiring specification for a node: one entry per rule. -/
abbrev NodeIncoming := List RuleIncoming

/-- Wiring specification for a layer: one entry per column. -/
abbrev LayerIncoming := List NodeIncoming

/-- Grid layer containing circuit nodes and their wiring information. -/
structure GridLayer (n : ℕ) where
  nodes : List (CircuitNode n)
  incoming : LayerIncoming

/-- Path input: routing choices for each formula at each level. Each step is `(targetColumn, inputLabel)`: `targetColumn = 0` stops; `targetColumn = k+1` routes to column `k`; `inputLabel` names the destination node's input wire. -/
abbrev PathInput := List (List (Nat × Nat))


/-- Initialize tokens: one per column at the top level with initial dependency vectors. -/
def initialize_tokens {n : Nat}
    (initial_vectors : List (List.Vector Bool n))
    (top_level : Nat) : List (Token n) :=
  initial_vectors.zipIdx.map fun (vec, col) =>
    { origin_column := col
      source_column := col
      current_level := top_level
      current_column := col
      dep_vector := vec
      input_label := 0 }                                                      

/-- Propagate tokens to the next level following path routing choices. -/
def propagate_tokens {n : Nat}
    (tokens : List (Token n))
    (paths : PathInput)
    (current_level : Nat)
    (num_levels : Nat)
    (outputs : List (List.Vector Bool n)) : List (Token n) :=
  tokens.filterMap fun token =>
    if h_path : token.origin_column < paths.length then
      let path := paths.get ⟨token.origin_column, h_path⟩
      if h_level : current_level > 0 ∧ num_levels - current_level - 1 < path.length then
        let step_index := num_levels - current_level - 1
        let edge_choice := path.get ⟨step_index, h_level.2⟩
        if edge_choice.1 = 0 then
          none
        else
          let target_column := edge_choice.1 - 1
          if h_out : token.current_column < outputs.length then
            some { origin_column := token.origin_column
                   source_column := token.current_column
                   current_level := current_level - 1
                   current_column := target_column
                   dep_vector := outputs.get ⟨token.current_column, h_out⟩
                   input_label := edge_choice.2 }
          else
            none
      else
        none
    else
      none


/-- Set ALL of a rule's activation bits to `b` (one-hot on/off), preserving its type and `ruleId`. -/
def setActivation {n : Nat} (r : Rule n) (b : Bool) : Rule n :=
  { r with activation := match r.activation with
    | ActivationBits.intro _      => ActivationBits.intro b
    | ActivationBits.elim _ _      => ActivationBits.elim b b
    | ActivationBits.repetition _ => ActivationBits.repetition b }

def selectorActive (rules_len sel i : Nat) : Bool :=
  match sel with
  | 0 => false
  | 1 => decide (i = rules_len - 1)
  | Nat.succ (Nat.succ k) => decide (i = k)

/-- Walks the rule list with an increasing index, setting the activation of each rule with the selector test at its index. -/
def activateRulesAux {n : Nat} (sel rules_len : Nat) :
    Nat → List (Rule n) → List (Rule n)
  | _, [] => []
  | idx, r :: rs =>
      setActivation r (selectorActive rules_len sel idx)
        :: activateRulesAux sel rules_len (idx + 1) rs

/-- Activation preserves rule IDs (needed for nodupIds invariant). -/
lemma activateRulesAux_ids {n : Nat} (sel rules_len : Nat) :
    ∀ idx (rs : List (Rule n)),
      (activateRulesAux sel rules_len idx rs).map (·.ruleId) = rs.map (·.ruleId)
  | idx, [] => by simp [activateRulesAux]
  | idx, r :: rs => by
      have ih := activateRulesAux_ids sel rules_len (idx + 1) rs
      simp [activateRulesAux, setActivation, ih]


/-- Activate a node's rules from an internally inferred rule selector (one-hot). -/
def activate_node_from_tokens {n : Nat}
    (node : CircuitNode n) (sel : Nat) : CircuitNode n :=
  let activated_rules := activateRulesAux sel node.rules.length 0 node.rules
  { rules := activated_rules
    nodupIds := by
      have h_ids : activated_rules.map (·.ruleId) = node.rules.map (·.ruleId) :=
        activateRulesAux_ids sel node.rules.length 0 node.rules
      simpa [activated_rules, h_ids] using node.nodupIds }


/-- For each required input column, takes the payload of its first available match. Missing columns contribute no payload. -/
def gather_rule_inputs {n : Nat}
  (rule_incoming : RuleIncoming)
  (available_inputs : List (Nat × List.Vector Bool n))
  : List (List.Vector Bool n) :=
  let result := rule_incoming.filterMap fun (required_col, _edge_id) =>
    available_inputs.find? (fun (col, _) => col = required_col) |>.map Prod.snd
  result

/-- Modified apply_activations that uses per-rule inputs. -/
def apply_activations_with_routing {n: Nat}
  (rules : List (Rule n))
  (masks : List Bool)
  (per_rule_inputs : List (List (List.Vector Bool n)))                             
: List (List.Vector Bool n) :=
  List.zipWith3
    (fun (r : Rule n) (m : Bool) (inputs : List (List.Vector Bool n)) =>
      if m then r.combine inputs                                   
      else List.Vector.replicate n false)
    rules masks per_rule_inputs

/-- Modified node_logic with proper input routing and conflict detection. -/
def node_logic_with_routing {n : Nat}
  (rules : List (Rule n))
  (node_incoming : NodeIncoming)
  (available_inputs : List (Nat × List.Vector Bool n))
  : (List.Vector Bool n) × Bool :=
  let acts := extract_activations rules
  let xor := multiple_xor acts
  let masks := and_bool_list xor acts
  let has_conflict := !xor && acts.any (· = true)
  let per_rule_inputs := rules.zipIdx.map fun (_rule, rule_idx) =>
    let rule_inc := node_incoming[rule_idx]!
    gather_rule_inputs rule_inc available_inputs

  let outs := apply_activations_with_routing rules masks per_rule_inputs

  let result := list_or outs
  (result, has_conflict)

/-- Flatten all non-repetition incoming wires into `(ruleIdx, slotIdx, sourceColumn)`. The repetition/self wire is reserved as input label `0`; flattened labels are therefore `k+1` for the `k`-th entry of this list. -/
def flattenIncomingAux : Nat → NodeIncoming → List (Nat × Nat × Nat)
  | _, [] => []
  | _, [_rep] => []
  | ruleIdx, inc :: rest =>
      inc.zipIdx.map (fun ((src, _edge), slotIdx) => (ruleIdx, slotIdx, src)) ++
        flattenIncomingAux (ruleIdx + 1) rest

def flattenIncoming (node_incoming : NodeIncoming) : List (Nat × Nat × Nat) :=
  flattenIncomingAux 0 node_incoming

def listGet? {α : Type*} : List α → Nat → Option α
  | [], _ => none
  | x :: _, 0 => some x
  | _ :: xs, Nat.succ k => listGet? xs k

/-- Decode a destination input label into `(ruleIdx, slotIdx, sourceColumn)`. Label `0` is always the repetition/self input (the last rule's first slot). Labels `k+1` address the flattened non-repetition incoming wires. -/
def decodeInputLabel (node_incoming : NodeIncoming) (label : Nat) :
    Option (Nat × Nat × Nat) :=
  match label with
  | 0 =>
      if 0 < node_incoming.length then
        let ruleIdx := node_incoming.length - 1
        match node_incoming[ruleIdx]! with
        | [] => none
        | (src, _edge) :: _ => some (ruleIdx, 0, src)
      else none
  | Nat.succ k =>
      listGet? (flattenIncoming node_incoming) k


def ruleSelectorForIndex (ruleIdx : Nat) : Nat :=
  ruleIdx + 2

def nodeError {n : Nat}
    (node : CircuitNode n) (node_incoming : NodeIncoming)
    (tokens : List (Token n)) : Bool :=
  match tokens with
  | [] => false
  | t :: _ =>
      match decodeInputLabel node_incoming t.input_label with
      | none => true
      | some (r, _slot, _src) =>
          let reqd := node_incoming[r]!
          let arity := reqd.length
          let ruleExists := decide (r < node.rules.length)
          let labelsOK := tokens.all (fun s =>
            match decodeInputLabel node_incoming s.input_label with
            | some (r', slot', src') =>
                decide (r' = r ∧ slot' < arity ∧ s.source_column = src')
            | none => false)
          let countOK := decide (tokens.length = arity)
          let slotsComplete := (List.range arity).all (fun i =>
            tokens.any (fun s =>
              match decodeInputLabel node_incoming s.input_label with
              | some (r', slot', src') =>
                  decide (r' = r ∧ slot' = i ∧ s.source_column = src')
              | none => false))
          ! (ruleExists && labelsOK && countOK && slotsComplete)

def selectedRuleIndex? {n : Nat}
    (node_incoming : NodeIncoming) (tokens : List (Token n)) : Option Nat :=
  match tokens with
  | [] => none
  | t :: _ => (decodeInputLabel node_incoming t.input_label).map (fun x => x.1)


def evaluate_node {n : Nat}
  (node : CircuitNode n)
  (node_incoming : NodeIncoming)
  (tokens_at_node : List (Token n))
  : (List.Vector Bool n) × Bool :=

  if tokens_at_node.isEmpty then
    (List.Vector.replicate n false, false)
  else if nodeError node node_incoming tokens_at_node then
    (List.Vector.replicate n false, true)
  else
    match selectedRuleIndex? node_incoming tokens_at_node with
    | none => (List.Vector.replicate n false, true)
    | some ruleIdx =>
        let available_inputs := tokens_at_node.map fun t => (t.source_column, t.dep_vector)
        let sel := ruleSelectorForIndex ruleIdx
        ((node_logic_with_routing (activate_node_from_tokens node sel).rules node_incoming available_inputs).fst,
         false)


end DLDS.Flow.Semantic
