import Mathlib.Data.Nat.SuccPred
import DLDS.Flow.Validity.BranchingGridSoundness

 


open DLDS.Flow.Semantic

namespace DLDS.Flow.GridCertificateSoundness

def _root_.DLDS.NaturalDeduction.Tree.nodeCount : DLDS.NaturalDeduction.Tree -> Nat
  | .hyp _ => 1
  | .intro _ _ premise => premise.nodeCount + 1
  | .elim _ _ major minor => major.nodeCount + minor.nodeCount + 1

theorem _root_.DLDS.NaturalDeduction.Tree.nodeCount_pos (tree : DLDS.NaturalDeduction.Tree) : 0 < tree.nodeCount := by
  induction tree <;> simp [DLDS.NaturalDeduction.Tree.nodeCount, *]

def _root_.DLDS.NaturalDeduction.Tree.formulas : DLDS.NaturalDeduction.Tree -> List Formula
  | .hyp formula => [formula]
  | .intro alpha beta premise =>
      alpha :: beta :: (alpha >> beta) :: premise.formulas
  | .elim alpha beta major minor =>
      alpha :: beta :: (alpha >> beta) :: (major.formulas ++ minor.formulas)

end DLDS.Flow.GridCertificateSoundness

namespace DLDS.Flow.Semantic
namespace BranchingGrid

open DLDS.Flow.GridCertificateSoundness

def FormulaCovered (fs : List Formula) (tree : DLDS.NaturalDeduction.Tree) : Prop :=
  forall formula, formula ∈ tree.formulas -> formula ∈ fs

/-- Returns the index of the first occurrence of the given formula in the list, using membership to bound the index. -/
def formulaColumnOf (fs : List Formula) {formula : Formula}
    (member : formula ∈ fs) : Fin fs.length :=
  { val := fs.idxOf formula
    isLt := List.idxOf_lt_length_of_mem member }

/-- Embeds a formula column into the carrier range by retaining its numerical index. -/
def liftFormulaCarrier (fs : List Formula) (total : Nat)
    (column : Fin fs.length) : Fin (fs.length + total) :=
  { val := column.val, isLt := by omega }


/-- The last carrier in a nonempty allocated node interval. -/
def allocatedRoot (fs : List Formula) (total offset count : Nat)
    (positive : 0 < count) (bound : offset + count ≤ total) :
    Fin (fs.length + total) :=
  { val := fs.length + offset + count - 1
    isLt := by omega }

theorem FormulaCovered.hyp {fs : List Formula} {formula : Formula}
    (covered : FormulaCovered fs (.hyp formula)) : formula ∈ fs := by
  exact covered formula (by simp [DLDS.NaturalDeduction.Tree.formulas])

theorem FormulaCovered.intro_premise {fs : List Formula}
    {alpha beta : Formula} {premise : DLDS.NaturalDeduction.Tree}
    (covered : FormulaCovered fs (.intro alpha beta premise)) :
    FormulaCovered fs premise := by
  intro formula member
  exact covered formula (by
    simp [DLDS.NaturalDeduction.Tree.formulas, member])

theorem FormulaCovered.intro_antecedent {fs : List Formula}
    {alpha beta : Formula} {premise : DLDS.NaturalDeduction.Tree}
    (covered : FormulaCovered fs (.intro alpha beta premise)) : alpha ∈ fs := by
  exact covered alpha (by simp [DLDS.NaturalDeduction.Tree.formulas])

theorem FormulaCovered.intro_conclusion {fs : List Formula}
    {alpha beta : Formula} {premise : DLDS.NaturalDeduction.Tree}
    (covered : FormulaCovered fs (.intro alpha beta premise)) :
    alpha >> beta ∈ fs := by
  exact covered (alpha >> beta) (by
    simp [DLDS.NaturalDeduction.Tree.formulas])

theorem FormulaCovered.elim_major {fs : List Formula}
    {alpha beta : Formula} {major minor : DLDS.NaturalDeduction.Tree}
    (covered : FormulaCovered fs (.elim alpha beta major minor)) :
    FormulaCovered fs major := by
  intro formula member
  exact covered formula (by
    simp [DLDS.NaturalDeduction.Tree.formulas, member])

theorem FormulaCovered.elim_minor {fs : List Formula}
    {alpha beta : Formula} {major minor : DLDS.NaturalDeduction.Tree}
    (covered : FormulaCovered fs (.elim alpha beta major minor)) :
    FormulaCovered fs minor := by
  intro formula member
  exact covered formula (by
    simp [DLDS.NaturalDeduction.Tree.formulas, member])

theorem FormulaCovered.elim_conclusion {fs : List Formula}
    {alpha beta : Formula} {major minor : DLDS.NaturalDeduction.Tree}
    (covered : FormulaCovered fs (.elim alpha beta major minor)) : beta ∈ fs := by
  exact covered beta (by simp [DLDS.NaturalDeduction.Tree.formulas])

theorem FormulaCovered.conclusion {fs : List Formula} {tree : DLDS.NaturalDeduction.Tree}
    (covered : FormulaCovered fs tree) : tree.conclusion ∈ fs := by
  cases tree with
  | hyp formula => exact covered.hyp
  | intro alpha beta premise => exact covered.intro_conclusion
  | elim alpha beta major minor => exact covered.elim_conclusion

/-- Compiles a covered deduction tree into branching instructions starting at the given offset. Formula coverage and the allocation bound supply the finite indices. -/
def compileCertifiedFrom (fs : List Formula) (total offset : Nat)
    (tree : DLDS.NaturalDeduction.Tree) (covered : FormulaCovered fs tree)
    (bound : offset + tree.nodeCount ≤ total) :
    List (BranchInstruction fs.length (fs.length + total)) :=
  match tree with
  | .hyp formula =>
      let column := formulaColumnOf fs covered.hyp
      let source := liftFormulaCarrier fs total column
      let root := allocatedRoot fs total offset 1 (by omega) (by
        simpa [DLDS.NaturalDeduction.Tree.nodeCount] using bound)
      [.fork source root]
  | .intro alpha beta premise =>
      let premiseProgram := compileCertifiedFrom fs total offset premise
        covered.intro_premise (by
          have full : offset + (premise.nodeCount + 1) ≤ total := by
            simpa [DLDS.NaturalDeduction.Tree.nodeCount] using bound
          omega)
      let premiseRoot := allocatedRoot fs total offset premise.nodeCount
        premise.nodeCount_pos (by
          have full : offset + (premise.nodeCount + 1) ≤ total := by
            simpa [DLDS.NaturalDeduction.Tree.nodeCount] using bound
          omega)
      let resultRoot := allocatedRoot fs total offset
        (premise.nodeCount + 1) (by omega) (by
          simpa [DLDS.NaturalDeduction.Tree.nodeCount] using bound)
      premiseProgram ++
        [.intro premiseRoot resultRoot
          (formulaColumnOf fs covered.intro_antecedent)
          (formulaColumnOf fs covered.intro_conclusion)]
  | .elim alpha beta major minor =>
      let majorProgram := compileCertifiedFrom fs total offset major
        covered.elim_major (by
          have full : offset + (major.nodeCount + minor.nodeCount + 1) ≤
              total := by
            simpa [DLDS.NaturalDeduction.Tree.nodeCount, Nat.add_assoc]
              using bound
          have positive := minor.nodeCount_pos
          omega)
      let minorProgram := compileCertifiedFrom fs total
        (offset + major.nodeCount) minor covered.elim_minor (by
          have full : offset + (major.nodeCount + minor.nodeCount + 1) ≤
              total := by
            simpa [DLDS.NaturalDeduction.Tree.nodeCount, Nat.add_assoc]
              using bound
          omega)
      let majorRoot := allocatedRoot fs total offset major.nodeCount
        major.nodeCount_pos (by
          have full : offset + (major.nodeCount + minor.nodeCount + 1) ≤
              total := by
            simpa [DLDS.NaturalDeduction.Tree.nodeCount, Nat.add_assoc]
              using bound
          have positive := minor.nodeCount_pos
          omega)
      let minorRoot := allocatedRoot fs total (offset + major.nodeCount)
        minor.nodeCount minor.nodeCount_pos (by
          have full : offset + (major.nodeCount + minor.nodeCount + 1) ≤
              total := by
            simpa [DLDS.NaturalDeduction.Tree.nodeCount, Nat.add_assoc]
              using bound
          omega)
      let resultRoot := allocatedRoot fs total offset
        (major.nodeCount + minor.nodeCount + 1) (by omega) (by
          simpa [DLDS.NaturalDeduction.Tree.nodeCount] using bound)
      majorProgram ++ minorProgram ++
        [.elim majorRoot minorRoot resultRoot
          (formulaColumnOf fs covered.elim_conclusion)]

/-- Compiles a covered deduction tree using its node count as the size parameter and zero as the starting offset. -/
def compileCertified (fs : List Formula) (tree : DLDS.NaturalDeduction.Tree)
    (covered : FormulaCovered fs tree) :
    List (BranchInstruction fs.length (fs.length + tree.nodeCount)) :=
  compileCertifiedFrom fs tree.nodeCount 0 tree covered (by simp)

theorem compileCertifiedFrom_length (fs : List Formula) (total offset : Nat)
    (tree : DLDS.NaturalDeduction.Tree) (covered : FormulaCovered fs tree)
    (bound : offset + tree.nodeCount ≤ total) :
    (compileCertifiedFrom fs total offset tree covered bound).length =
      tree.nodeCount := by
  induction tree generalizing offset with
  | hyp formula => simp [compileCertifiedFrom, DLDS.NaturalDeduction.Tree.nodeCount]
  | intro alpha beta premise ih =>
      simp [compileCertifiedFrom, DLDS.NaturalDeduction.Tree.nodeCount, ih]
  | elim alpha beta major minor ihMajor ihMinor =>
      simp [compileCertifiedFrom, DLDS.NaturalDeduction.Tree.nodeCount,
        ihMajor, ihMinor, Nat.add_assoc]

theorem compileCertified_length (fs : List Formula) (tree : DLDS.NaturalDeduction.Tree)
    (covered : FormulaCovered fs tree) :
    (compileCertified fs tree covered).length = tree.nodeCount := by
  exact compileCertifiedFrom_length fs tree.nodeCount 0 tree covered (by simp)

def encodeCertifiedNDTree (fs : List Formula) (tree : DLDS.NaturalDeduction.Tree)
    (covered : FormulaCovered fs tree) :
    OccurrenceAssignment fs.length tree.nodeCount (fs.length + tree.nodeCount) :=
  fun row => (compileCertified fs tree covered).get
    (Fin.cast (compileCertified_length fs tree covered).symm row)

@[simp] theorem occurrenceProgram_encodeCertifiedNDTree
    (fs : List Formula) (tree : DLDS.NaturalDeduction.Tree) (covered : FormulaCovered fs tree) :
    occurrenceProgram (encodeCertifiedNDTree fs tree covered) =
      compileCertified fs tree covered := by
  let program := compileCertified fs tree covered
  let lengthEq : program.length = tree.nodeCount :=
    compileCertified_length fs tree covered
  calc
    occurrenceProgram (encodeCertifiedNDTree fs tree covered) =
        List.ofFn (fun row : Fin tree.nodeCount =>
          program.get (Fin.cast lengthEq.symm row)) := by
            rfl
    _ = List.ofFn program.get := (List.ofFn_congr lengthEq program.get).symm
    _ = program := List.ofFn_get program
    _ = compileCertified fs tree covered := rfl


def CarriesAt (fs : List Formula) {K : Nat}
    (state : BranchState fs.length K) (carrier : Fin K)
    (column : Fin fs.length) (tree : DLDS.NaturalDeduction.Tree) : Prop :=
  exists level, state carrier = some (mkToken fs carrier column level tree)

def SourcesReady (fs : List Formula) (total : Nat)
    (state : BranchState fs.length (fs.length + total)) : Prop :=
  forall column, CarriesAt fs state (liftFormulaCarrier fs total column)
    column (.hyp (fs.get column))

def InAllocatedInterval (fs : List Formula) (offset count : Nat)
    {total : Nat} (carrier : Fin (fs.length + total)) : Prop :=
  fs.length + offset ≤ carrier.val /\
    carrier.val < fs.length + offset + count

def IntervalEmpty (fs : List Formula) (offset count : Nat)
    {total : Nat} (state : BranchState fs.length (fs.length + total)) : Prop :=
  forall carrier, InAllocatedInterval fs offset count carrier ->
    state carrier = none

def PayloadPreservedAt (fs : List Formula) {K : Nat}
    (before after : BranchState fs.length K) (carrier : Fin K) : Prop :=
  (forall column tree, CarriesAt fs before carrier column tree ->
      CarriesAt fs after carrier column tree) /\
    (before carrier = none -> after carrier = none)

def FramePreserved (fs : List Formula) (offset count : Nat) {total : Nat}
    (before after : BranchState fs.length (fs.length + total)) : Prop :=
  forall carrier, Not (InAllocatedInterval fs offset count carrier) ->
    PayloadPreservedAt fs before after carrier

structure CompilerRunSpec (fs : List Formula) (total offset : Nat)
    (tree : DLDS.NaturalDeduction.Tree)
    (before : BranchState fs.length (fs.length + total))
    (rootCarrier : Fin (fs.length + total))
    (rootColumn : Fin fs.length)
    (result : EvalResult fs.length (fs.length + total)) : Prop where
  noError : result.error = false
  root : CarriesAt fs result.state rootCarrier rootColumn tree
  cleared : forall carrier,
    InAllocatedInterval fs offset tree.nodeCount carrier ->
    carrier ≠ rootCarrier ->
    result.state carrier = none
  frame : FramePreserved fs offset tree.nodeCount before result.state

theorem get_formulaColumnOf (fs : List Formula) {formula : Formula}
    (member : formula ∈ fs) :
    fs.get (formulaColumnOf fs member) = formula := by
  exact List.getElem_idxOf (List.idxOf_lt_length_of_mem member)


theorem none_ageState (fs : List Formula) {K level : Nat}
    {state : BranchState fs.length K} {carrier : Fin K}
    (empty : state carrier = none) :
    ageState level state carrier = none := by
  simp [ageState, empty]

theorem initial_sources_ready (fs : List Formula) (total height : Nat) :
    SourcesReady fs total (initialState fs (fs.length + total) height) := by
  intro column
  refine ⟨height, ?_⟩
  simp [initialState, liftFormulaCarrier, mkToken, column.isLt]

theorem initial_interval_empty (fs : List Formula) (total offset count height : Nat) :
    IntervalEmpty fs offset count
      (initialState fs (fs.length + total) height) := by
  intro carrier inInterval
  rcases inInterval with ⟨lower, upper⟩
  have notSource : Not (carrier.val < fs.length) := by omega
  simp [initialState, notSource]

theorem evalProgramList_append (fs : List Formula) {K : Nat}
    (level : Nat) (state : BranchState fs.length K) (error : Bool)
    (first second : List (BranchInstruction fs.length K)) :
    evalProgramList fs level state error (first ++ second) =
      let middle := evalProgramList fs level state error first
      evalProgramList fs (level - first.length) middle.state middle.error second := by
  induction first generalizing level state error with
  | nil => simp [evalProgramList]
  | cons instruction rest ih =>
      simp only [List.cons_append, evalProgramList]
      rw [ih]
      simp [Nat.sub_sub, Nat.add_comm]

theorem carriesAt_set_ne_after_age (fs : List Formula) {K level : Nat}
    {state : BranchState fs.length K} {carrier target : Fin K}
    {column : Fin fs.length} {tree : DLDS.NaturalDeduction.Tree} {value : Option (BranchToken fs.length K)}
    (different : carrier ≠ target)
    (carries : CarriesAt fs state carrier column tree) :
    CarriesAt fs ((ageState level state).set target value)
      carrier column tree := by
  unfold CarriesAt at carries ⊢
  obtain ⟨priorLevel, atCarrier⟩ := carries
  refine ⟨level, ?_⟩
  rw [BranchState.set_ne _ _ _ _ different]
  simp [ageState, atCarrier, ageToken, mkToken]

theorem none_set_ne_after_age (fs : List Formula) {K level : Nat}
    {state : BranchState fs.length K} {carrier target : Fin K}
    {value : Option (BranchToken fs.length K)}
    (different : carrier ≠ target) (empty : state carrier = none) :
    (ageState level state).set target value carrier = none := by
  rw [BranchState.set_ne _ _ _ _ different]
  exact none_ageState fs empty

theorem carriesAt_set_ne (fs : List Formula) {K : Nat}
    {state : BranchState fs.length K} {carrier target : Fin K}
    {column : Fin fs.length} {tree : DLDS.NaturalDeduction.Tree} {value : Option (BranchToken fs.length K)}
    (different : carrier ≠ target)
    (carries : CarriesAt fs state carrier column tree) :
    CarriesAt fs (state.set target value) carrier column tree := by
  unfold CarriesAt at carries ⊢
  obtain ⟨level, atCarrier⟩ := carries
  exact ⟨level, by simpa [BranchState.set, different] using atCarrier⟩

theorem none_set_ne (fs : List Formula) {K : Nat}
    {state : BranchState fs.length K} {carrier target : Fin K}
    {value : Option (BranchToken fs.length K)}
    (different : carrier ≠ target) (empty : state carrier = none) :
    state.set target value carrier = none := by
  simpa [BranchState.set, different] using empty

theorem executeFork_spec (fs : List Formula) {K level : Nat}
    (state : BranchState fs.length K) (parent child : Fin K)
    (column : Fin fs.length) (tree : DLDS.NaturalDeduction.Tree)
    (different : parent ≠ child)
    (parentCarries : CarriesAt fs state parent column tree)
    (childEmpty : state child = none) :
    let result := executeInstruction fs level state (.fork parent child)
    result.error = false /\
      CarriesAt fs result.state child column tree /\
      forall carrier, carrier ≠ child ->
        PayloadPreservedAt fs state result.state carrier := by
  obtain ⟨priorLevel, parentAt⟩ := parentCarries
  have agedParent : ageState level state parent =
      some (mkToken fs parent column level tree) := by
    simp [ageState, parentAt, ageToken, mkToken]
  have agedChild : ageState level state child = none :=
    none_ageState fs childEmpty
  simp only [executeInstruction, agedParent, agedChild]
  simp [different]
  constructor
  · refine ⟨level, ?_⟩
    simp [BranchState.set, mkToken]
  · intro carrier notChild
    constructor
    · intro otherColumn otherTree carries
      exact carriesAt_set_ne_after_age fs notChild carries
    · intro empty
      exact none_set_ne_after_age fs notChild empty

theorem executeIntro_spec (fs : List Formula) {K level : Nat}
    (state : BranchState fs.length K) (premise result : Fin K)
    (premiseColumn antecedent conclusion : Fin fs.length)
    (alpha beta : Formula) (tree : DLDS.NaturalDeduction.Tree)
    (different : premise ≠ result)
    (premiseCarries : CarriesAt fs state premise premiseColumn tree)
    (resultEmpty : state result = none)
    (premiseFormula : fs.get premiseColumn = beta)
    (antecedentFormula : fs.get antecedent = alpha)
    (conclusionFormula : fs.get conclusion = alpha >> beta) :
    let step := executeInstruction fs level state
      (.intro premise result antecedent conclusion)
    step.error = false /\
      CarriesAt fs step.state result conclusion (.intro alpha beta tree) /\
      step.state premise = none /\
      forall carrier, carrier ≠ premise -> carrier ≠ result ->
        PayloadPreservedAt fs state step.state carrier := by
  obtain ⟨priorLevel, premiseAt⟩ := premiseCarries
  have agedPremise : ageState level state premise =
      some (mkToken fs premise premiseColumn level tree) := by
    simp [ageState, premiseAt, ageToken, mkToken]
  have agedResult : ageState level state result = none :=
    none_ageState fs resultEmpty
  simp only [executeInstruction, agedPremise, mkToken]
  rw [premiseFormula, antecedentFormula, conclusionFormula]
  simp [carrierAvailableAfterOne, different, agedResult]
  constructor
  · refine ⟨level, ?_⟩
    simp [BranchState.set, mkToken]
  · intro carrier notPremise notResult
    constructor
    · intro column otherTree carries
      apply carriesAt_set_ne fs notResult
      exact carriesAt_set_ne_after_age fs notPremise carries
    · intro empty
      apply none_set_ne fs notResult
      exact none_set_ne_after_age fs notPremise empty

theorem executeElim_spec (fs : List Formula) {K level : Nat}
    (state : BranchState fs.length K) (major minor result : Fin K)
    (majorColumn minorColumn conclusion : Fin fs.length)
    (alpha beta : Formula) (majorTree minorTree : DLDS.NaturalDeduction.Tree)
    (majorMinor : major ≠ minor) (majorResult : major ≠ result)
    (minorResult : minor ≠ result)
    (majorCarries : CarriesAt fs state major majorColumn majorTree)
    (minorCarries : CarriesAt fs state minor minorColumn minorTree)
    (resultEmpty : state result = none)
    (majorFormula : fs.get majorColumn = alpha >> beta)
    (minorFormula : fs.get minorColumn = alpha)
    (conclusionFormula : fs.get conclusion = beta) :
    let step := executeInstruction fs level state
      (.elim major minor result conclusion)
    step.error = false /\
      CarriesAt fs step.state result conclusion
        (.elim alpha beta majorTree minorTree) /\
      step.state major = none /\
      step.state minor = none /\
      forall carrier, carrier ≠ major -> carrier ≠ minor ->
        carrier ≠ result -> PayloadPreservedAt fs state step.state carrier := by
  obtain ⟨majorLevel, majorAt⟩ := majorCarries
  obtain ⟨minorLevel, minorAt⟩ := minorCarries
  have agedMajor : ageState level state major =
      some (mkToken fs major majorColumn level majorTree) := by
    simp [ageState, majorAt, ageToken, mkToken]
  have agedMinor : ageState level state minor =
      some (mkToken fs minor minorColumn level minorTree) := by
    simp [ageState, minorAt, ageToken, mkToken]
  have agedResult : ageState level state result = none :=
    none_ageState fs resultEmpty
  simp only [executeInstruction, agedMajor, agedMinor, mkToken]
  rw [majorFormula, minorFormula, conclusionFormula]
  simp [carrierAvailableAfterTwo, majorMinor, majorResult, minorResult,
    agedResult]
  constructor
  · refine ⟨level, ?_⟩
    simp [BranchState.set, mkToken]
  · intro carrier notMajor notMinor notResult
    constructor
    · intro column otherTree carries
      apply carriesAt_set_ne fs notResult
      apply carriesAt_set_ne fs notMinor
      exact carriesAt_set_ne_after_age fs notMajor carries
    · intro empty
      apply none_set_ne fs notResult
      apply none_set_ne fs notMinor
      exact none_set_ne_after_age fs notMajor empty

theorem compileCertified_hyp_correct (fs : List Formula) (total offset level : Nat)
    (formula : Formula) (covered : FormulaCovered fs (.hyp formula))
    (bound : offset + (DLDS.NaturalDeduction.Tree.hyp formula).nodeCount ≤ total)
    (state : BranchState fs.length (fs.length + total))
    (sources : SourcesReady fs total state)
    (empty : IntervalEmpty fs offset (DLDS.NaturalDeduction.Tree.hyp formula).nodeCount state) :
    let root := allocatedRoot fs total offset (DLDS.NaturalDeduction.Tree.hyp formula).nodeCount
      (DLDS.NaturalDeduction.Tree.hyp formula).nodeCount_pos bound
    let column := formulaColumnOf fs covered.conclusion
    let result := evalProgramList fs level state false
      (compileCertifiedFrom fs total offset (.hyp formula) covered bound)
    CompilerRunSpec fs total offset (.hyp formula) state root column result := by
  let column := formulaColumnOf fs covered.hyp
  let source := liftFormulaCarrier fs total column
  let root := allocatedRoot fs total offset 1 (by omega) (by
    simpa [DLDS.NaturalDeduction.Tree.nodeCount] using bound)
  have sourceCarries : CarriesAt fs state source column (.hyp formula) := by
    have ready := sources column
    have formulaAt : fs.get column = formula := by
      simpa [column] using get_formulaColumnOf fs covered.hyp
    rw [formulaAt] at ready
    exact ready
  have rootIn : InAllocatedInterval fs offset 1 root := by
    constructor <;> simp [root, allocatedRoot]
  have rootEmpty : state root = none := by
    apply empty root
    simpa [DLDS.NaturalDeduction.Tree.nodeCount] using rootIn
  have different : source ≠ root := by
    intro equal
    have values := Fin.val_eq_of_eq equal
    simp [source, liftFormulaCarrier, column, formulaColumnOf,
      root, allocatedRoot] at values
    have idxBound := List.idxOf_lt_length_of_mem covered.hyp
    omega
  let step := executeInstruction fs (level - 1) state (.fork source root)
  let final : EvalResult fs.length (fs.length + total) :=
    { state := step.state, error := step.error }
  have stepSpec := executeFork_spec fs state source root column (.hyp formula)
    different sourceCarries rootEmpty (level := level - 1)
  have resultEq :
      evalProgramList fs level state false
        (compileCertifiedFrom fs total offset (.hyp formula) covered bound) =
      final := by
    simp [compileCertifiedFrom, evalProgramList, final, step, source, root, column]
  rw [resultEq]
  refine {
    noError := stepSpec.1
    root := ?_
    cleared := ?_
    frame := ?_ }
  · simpa [root, column, DLDS.NaturalDeduction.Tree.nodeCount] using
      stepSpec.2.1
  · intro carrier inInterval notRoot
    rcases inInterval with ⟨lower, upper⟩
    have sameValue : carrier.val = root.val := by
      simp [root, allocatedRoot,
        DLDS.NaturalDeduction.Tree.nodeCount] at lower upper ⊢
      omega
    exact False.elim (notRoot (Fin.ext sameValue))
  · intro carrier outside
    apply stepSpec.2.2 carrier
    intro equal
    apply outside
    subst carrier
    simpa [DLDS.NaturalDeduction.Tree.nodeCount] using rootIn

theorem compileCertified_intro_of_premise_correct
    (fs : List Formula) (total offset level : Nat)
    (alpha beta : Formula) (premise : DLDS.NaturalDeduction.Tree)
    (covered : FormulaCovered fs (.intro alpha beta premise))
    (bound : offset + (DLDS.NaturalDeduction.Tree.intro alpha beta premise).nodeCount ≤ total)
    (wellFormed : (DLDS.NaturalDeduction.Tree.intro alpha beta premise).wellFormedB = true)
    (state : BranchState fs.length (fs.length + total))
    (empty : IntervalEmpty fs offset
      (DLDS.NaturalDeduction.Tree.intro alpha beta premise).nodeCount state)
    (premiseSpec :
      let premiseCovered := covered.intro_premise
      let premiseBound : offset + premise.nodeCount ≤ total := by
        have full : offset + (premise.nodeCount + 1) ≤ total := by
          simpa [DLDS.NaturalDeduction.Tree.nodeCount] using bound
        omega
      let premiseRoot := allocatedRoot fs total offset premise.nodeCount
        premise.nodeCount_pos premiseBound
      let premiseColumn := formulaColumnOf fs premiseCovered.conclusion
      let premiseResult := evalProgramList fs level state false
        (compileCertifiedFrom fs total offset premise premiseCovered premiseBound)
      CompilerRunSpec fs total offset premise state premiseRoot premiseColumn
        premiseResult) :
    let root := allocatedRoot fs total offset
      (DLDS.NaturalDeduction.Tree.intro alpha beta premise).nodeCount
      (DLDS.NaturalDeduction.Tree.intro alpha beta premise).nodeCount_pos bound
    let column := formulaColumnOf fs covered.conclusion
    let result := evalProgramList fs level state false
      (compileCertifiedFrom fs total offset (.intro alpha beta premise)
        covered bound)
    CompilerRunSpec fs total offset (.intro alpha beta premise)
      state root column result := by
  simp only [DLDS.NaturalDeduction.Tree.wellFormedB, Bool.and_eq_true, beq_iff_eq] at wellFormed
  obtain ⟨premiseWellFormed, premiseConclusion⟩ := wellFormed
  let premiseCovered := covered.intro_premise
  have premiseBound : offset + premise.nodeCount ≤ total := by
    have full : offset + (premise.nodeCount + 1) ≤ total := by
      simpa [DLDS.NaturalDeduction.Tree.nodeCount] using bound
    omega
  let premiseRoot := allocatedRoot fs total offset premise.nodeCount
    premise.nodeCount_pos premiseBound
  let root := allocatedRoot fs total offset (premise.nodeCount + 1)
    (by omega) (by
      simpa [DLDS.NaturalDeduction.Tree.nodeCount] using bound)
  let premiseColumn := formulaColumnOf fs premiseCovered.conclusion
  let antecedentColumn := formulaColumnOf fs covered.intro_antecedent
  let conclusionColumn := formulaColumnOf fs covered.intro_conclusion
  let premiseProgram :=
    compileCertifiedFrom fs total offset premise premiseCovered premiseBound
  let premiseResult := evalProgramList fs level state false premiseProgram
  have pSpec : CompilerRunSpec fs total offset premise state premiseRoot
      premiseColumn premiseResult := by
    simpa [premiseCovered, premiseBound, premiseRoot, premiseColumn,
      premiseProgram, premiseResult] using premiseSpec
  have rootInFull : InAllocatedInterval fs offset (premise.nodeCount + 1) root := by
    constructor <;> simp [root, allocatedRoot]
  have premiseRootInPremise :
      InAllocatedInterval fs offset premise.nodeCount premiseRoot := by
    constructor
    · change fs.length + offset ≤
        fs.length + offset + premise.nodeCount - 1
      have premisePositive := premise.nodeCount_pos
      omega
    · change fs.length + offset + premise.nodeCount - 1 <
        fs.length + offset + premise.nodeCount
      have premisePositive := premise.nodeCount_pos
      omega
  have premiseRootInFull :
      InAllocatedInterval fs offset (premise.nodeCount + 1) premiseRoot := by
    rcases premiseRootInPremise with ⟨lower, upper⟩
    exact ⟨lower, by omega⟩
  have rootOutsidePremise :
      Not (InAllocatedInterval fs offset premise.nodeCount root) := by
    intro inside
    rcases inside with ⟨lower, upper⟩
    simp [root, allocatedRoot] at upper
  have rootEmptyBefore : state root = none := by
    apply empty root
    simpa [DLDS.NaturalDeduction.Tree.nodeCount] using rootInFull
  have rootEmpty : premiseResult.state root = none :=
    (pSpec.frame root rootOutsidePremise).2 rootEmptyBefore
  have premiseRootNe : premiseRoot ≠ root := by
    intro equal
    have values := Fin.val_eq_of_eq equal
    simp [premiseRoot, root, allocatedRoot] at values
    have premisePositive := premise.nodeCount_pos
    omega
  have premiseFormula : fs.get premiseColumn = beta := by
    rw [get_formulaColumnOf fs premiseCovered.conclusion]
    exact premiseConclusion
  have antecedentFormula : fs.get antecedentColumn = alpha :=
    get_formulaColumnOf fs covered.intro_antecedent
  have conclusionFormula : fs.get conclusionColumn = alpha >> beta :=
    get_formulaColumnOf fs covered.intro_conclusion
  let step := executeInstruction fs
    (level - premiseProgram.length - 1) premiseResult.state
    (.intro premiseRoot root antecedentColumn conclusionColumn)
  let final : EvalResult fs.length (fs.length + total) :=
    { state := step.state, error := step.error }
  have stepSpec := executeIntro_spec fs premiseResult.state premiseRoot root
    premiseColumn antecedentColumn conclusionColumn alpha beta premise
    premiseRootNe pSpec.root rootEmpty premiseFormula antecedentFormula
    conclusionFormula (level := level - premiseProgram.length - 1)
  have resultEq :
      evalProgramList fs level state false
        (compileCertifiedFrom fs total offset (.intro alpha beta premise)
          covered bound) = final := by
    rw [show compileCertifiedFrom fs total offset (.intro alpha beta premise)
        covered bound = premiseProgram ++
          [.intro premiseRoot root antecedentColumn conclusionColumn] by
      rfl]
    rw [evalProgramList_append]
    simp [premiseResult, pSpec.noError, evalProgramList, step, final]
  rw [resultEq]
  refine {
    noError := stepSpec.1
    root := ?_
    cleared := ?_
    frame := ?_ }
  · simpa [root, conclusionColumn,
      DLDS.NaturalDeduction.Tree.nodeCount] using stepSpec.2.1
  · intro carrier inFull notRoot
    by_cases isPremiseRoot : carrier = premiseRoot
    · subst carrier
      exact stepSpec.2.2.1
    · have inPremise : InAllocatedInterval fs offset premise.nodeCount carrier := by
        rcases inFull with ⟨lower, upper⟩
        constructor
        · exact lower
        · have notLast : carrier.val ≠ root.val := by
            intro values
            exact notRoot (Fin.ext values)
          simp [root, allocatedRoot,
            DLDS.NaturalDeduction.Tree.nodeCount] at upper notLast ⊢
          have premisePositive := premise.nodeCount_pos
          omega
      have emptyAfterPremise := pSpec.cleared carrier inPremise isPremiseRoot
      exact (stepSpec.2.2.2 carrier isPremiseRoot notRoot).2
        emptyAfterPremise
  · intro carrier outsideFull
    have outsidePremise :
        Not (InAllocatedInterval fs offset premise.nodeCount carrier) := by
      intro inside
      apply outsideFull
      rcases inside with ⟨lower, upper⟩
      constructor <;> simp_all [DLDS.NaturalDeduction.Tree.nodeCount]
      omega
    have notPremiseRoot : carrier ≠ premiseRoot := by
      intro equal
      apply outsideFull
      subst carrier
      exact premiseRootInFull
    have notRoot : carrier ≠ root := by
      intro equal
      apply outsideFull
      subst carrier
      simpa [DLDS.NaturalDeduction.Tree.nodeCount] using rootInFull
    have firstPreserved := pSpec.frame carrier outsidePremise
    have secondPreserved := stepSpec.2.2.2 carrier notPremiseRoot notRoot
    constructor
    · intro column tree carries
      exact secondPreserved.1 column tree
        (firstPreserved.1 column tree carries)
    · intro wasEmpty
      exact secondPreserved.2 (firstPreserved.2 wasEmpty)

end BranchingGrid
end DLDS.Flow.Semantic
