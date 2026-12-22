import Mathlib.Data.Fintype.Sigma
import Mathlib.Data.Fintype.Sum
import Mathlib.Tactic.DeriveFintype
import DLDS.Flow.Grid.NaturalDeduction.GridSoundness

 

 

namespace DLDS.Flow.Semantic
namespace BranchingGrid

open DLDS.Flow.GridCertificateSoundness

abbrev CarrierId (K : Nat) := Fin K

structure BranchToken (n K : Nat) where
  carrier : CarrierId K
  formulaColumn : Fin n
  currentLevel : Nat
  dependency : List.Vector Bool n
  tree : DLDS.NaturalDeduction.Tree
  deriving BEq

/-- A finite register file. -/
abbrev BranchState (n K : Nat) := CarrierId K -> Option (BranchToken n K)

/-- The uniform branching row alphabet. Formula columns are explicit where an introduction names its antecedent and expected conclusion, or an elimination names its expected conclusion. -/
inductive BranchInstruction (n K : Nat) where
  | idle
  | stop (carrier : CarrierId K)
  | move (source target : CarrierId K)
  | fork (parent child : CarrierId K)
  | intro (premise result : CarrierId K)
      (antecedent conclusion : Fin n)
  | elim (major minor result : CarrierId K) (conclusion : Fin n)
  deriving DecidableEq, Repr, Fintype

/-- Occurrence-sensitive coordinates are rows. Each row instruction contains the carrier IDs that it reads or writes. -/
abbrev OccurrenceAssignment (n height K : Nat) :=
  Fin height -> BranchInstruction n K


def BranchState.set {n K : Nat} (state : BranchState n K)
    (carrier : CarrierId K) (value : Option (BranchToken n K)) :
    BranchState n K :=
  fun other => if other = carrier then value else state other

@[simp] theorem BranchState.set_eq {n K : Nat} (state : BranchState n K)
    (carrier : CarrierId K) (value : Option (BranchToken n K)) :
    state.set carrier value carrier = value := by
  simp [BranchState.set]

@[simp] theorem BranchState.set_ne {n K : Nat} (state : BranchState n K)
    (carrier other : CarrierId K) (value : Option (BranchToken n K))
    (hne : Not (other = carrier)) :
    state.set carrier value other = state other := by
  simp [BranchState.set, hne]

/-- Builds a token with the supplied carrier, formula column, level and tree, encoding that tree’s dependencies as a Boolean vector. -/
def mkToken (fs : List Formula) {K : Nat} (carrier : CarrierId K)
    (formulaColumn : Fin fs.length) (level : Nat) (tree : DLDS.NaturalDeduction.Tree) :
    BranchToken fs.length K where
  carrier := carrier
  formulaColumn := formulaColumn
  currentLevel := level
  dependency := depVector fs tree.dependencies
  tree := tree

/-- Replaces the current level of a token with the supplied level. -/
def ageToken {n K : Nat} (level : Nat) (token : BranchToken n K) :
    BranchToken n K :=
  { token with currentLevel := level }

def ageState {n K : Nat} (level : Nat) (state : BranchState n K) :
    BranchState n K :=
  fun carrier => (state carrier).map (ageToken level)

/-- One initial hypothesis carrier for each formula column that fits in the budget. The evaluator records an error when `n > K`; accepting runs therefore start with exactly one carrier per formula. -/
def initialState (fs : List Formula) (K height : Nat) :
    BranchState fs.length K :=
  fun carrier =>
    if h : carrier.val < fs.length then
      let column : Fin fs.length := { val := carrier.val, isLt := h }
      some (mkToken fs carrier column height (.hyp (fs.get column)))
    else
      none

def liveTokens {n K : Nat} (state : BranchState n K) :
    List (BranchToken n K) :=
  (List.finRange K).filterMap state

structure StepResult (n K : Nat) where
  state : BranchState n K
  error : Bool

def carrierAvailableAfterOne {n K : Nat} (state : BranchState n K)
    (consumed target : CarrierId K) : Bool :=
  decide (target = consumed) || (state target).isNone

def carrierAvailableAfterTwo {n K : Nat} (state : BranchState n K)
    (first second target : CarrierId K) : Bool :=
  decide (target = first) || decide (target = second) || (state target).isNone

/-- Execute one row. Untouched carriers persist. `fork` is the only action that increases the number of live occurrences, and it copies formula, dependency and proof tree exactly. -/
def executeInstruction (fs : List Formula) {K : Nat} (level : Nat)
    (state : BranchState fs.length K)
    (instruction : BranchInstruction fs.length K) :
    StepResult fs.length K :=
  let aged := ageState level state
  match instruction with
  | .idle => { state := aged, error := false }
  | .stop carrier =>
      match aged carrier with
      | none => { state := aged, error := true }
      | some _ => { state := aged.set carrier none, error := false }
  | .move source target =>
      match aged source with
      | none => { state := aged, error := true }
      | some token =>
          if carrierAvailableAfterOne aged source target then
            let cleared := aged.set source none
            let moved := { token with carrier := target }
            { state := cleared.set target (some moved), error := false }
          else
            { state := aged, error := true }
  | .fork parent child =>
      match aged parent with
      | none => { state := aged, error := true }
      | some token =>
          if parent = child || (aged child).isSome then
            { state := aged, error := true }
          else
            let copied := { token with carrier := child }
            { state := aged.set child (some copied), error := false }
  | .intro premise result antecedent conclusion =>
      match aged premise with
      | none => { state := aged, error := true }
      | some token =>
          let alpha := fs.get antecedent
          let beta := fs.get token.formulaColumn
          if decide (fs.get conclusion = alpha >> beta) &&
              carrierAvailableAfterOne aged premise result then
            let tree := DLDS.NaturalDeduction.Tree.intro alpha beta token.tree
            let cleared := aged.set premise none
            { state := cleared.set result
                (some (mkToken fs result conclusion level tree)), error := false }
          else
            { state := aged, error := true }
  | .elim major minor result conclusion =>
      match aged major, aged minor with
      | some majorToken, some minorToken =>
          if major = minor then
            { state := aged, error := true }
          else
            match fs.get majorToken.formulaColumn with
            | .atom _ => { state := aged, error := true }
            | .implication alpha beta =>
                if decide (fs.get minorToken.formulaColumn = alpha) &&
                    decide (fs.get conclusion = beta) &&
                    carrierAvailableAfterTwo aged major minor result then
                  let tree := DLDS.NaturalDeduction.Tree.elim alpha beta
                    majorToken.tree minorToken.tree
                  let cleared := (aged.set major none).set minor none
                  { state := cleared.set result
                      (some (mkToken fs result conclusion level tree)),
                    error := false }
                else
                  { state := aged, error := true }
      | _, _ => { state := aged, error := true }

structure EvalResult (n K : Nat) where
  state : BranchState n K
  error : Bool

/-- Executes a list of instructions in descending level order, passing the state to the next instruction and taking the Boolean disjunction of all errors. -/
def evalProgramList (fs : List Formula) {K : Nat} :
    Nat -> BranchState fs.length K -> Bool ->
      List (BranchInstruction fs.length K) -> EvalResult fs.length K
  | _, state, error, [] => { state := state, error := error }
  | level, state, error, instruction :: rest =>
      let step := executeInstruction fs (level - 1) state instruction
      evalProgramList fs (level - 1) step.state (error || step.error) rest

def occurrenceProgram {fs : List Formula} {height K : Nat}
    (assignment : OccurrenceAssignment fs.length height K) :
    List (BranchInstruction fs.length K) :=
  List.ofFn assignment

def evalOccurrence (fs : List Formula) (height K : Nat)
    (assignment : OccurrenceAssignment fs.length height K) :
    EvalResult fs.length K :=
  evalProgramList fs height (initialState fs K height)
    (decide (K < fs.length)) (occurrenceProgram assignment)

def dependencySupportedB (fs : List Formula) (tree : DLDS.NaturalDeduction.Tree) : Bool :=
  tree.dependencies.all fun formula => fs.contains formula

def tokenValidB (fs : List Formula) {K : Nat}
    (token : BranchToken fs.length K) : Bool :=
  token.tree.wellFormedB &&
    (fs.get token.formulaColumn == token.tree.conclusion) &&
    (token.dependency == depVector fs token.tree.dependencies) &&
    dependencySupportedB fs token.tree

def tokenAcceptsB (fs : List Formula) (goal : Formula) (height : Nat) {K : Nat}
    (token : BranchToken fs.length K) : Bool :=
  tokenValidB fs token && (token.tree.conclusion == goal) &&
    token.dependency.toList.all (fun bit => bit = false) &&
    decide (token.tree.height <= height)

def acceptedToken? (fs : List Formula) (goal : Formula) (height : Nat) {K : Nat}
    (state : BranchState fs.length K) : Option (BranchToken fs.length K) :=
  (liveTokens state).find? (tokenAcceptsB fs goal height)

/-- Evaluates the assignment and accepts when the execution has no error and its resulting state contains an accepted token for the goal. -/
def occurrenceMarkedB (fs : List Formula) (goal : Formula)
    (height K : Nat)
    (assignment : OccurrenceAssignment fs.length height K) : Bool :=
  let result := evalOccurrence fs height K assignment
  !result.error && (acceptedToken? fs goal height result.state).isSome


def extractOccurrenceGoalCone (fs : List Formula) (goal : Formula)
    (height K : Nat)
    (assignment : OccurrenceAssignment fs.length height K) : Option DLDS.NaturalDeduction.Tree :=
  (acceptedToken? fs goal height
    (evalOccurrence fs height K assignment).state).map
    (fun token => token.tree)




end BranchingGrid
end DLDS.Flow.Semantic
