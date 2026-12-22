import DLDS.Flow.Grid.CertifiedIntroduction


open DLDS.Flow.Semantic
namespace DLDS.Flow.Semantic
namespace BranchingGrid
open DLDS.Flow.GridCertificateSoundness

theorem compileCertified_elim_of_children_correct
    (fs : List Formula) (total offset level : Nat)
    (alpha beta : Formula) (major minor : DLDS.NaturalDeduction.Tree)
    (covered : FormulaCovered fs (.elim alpha beta major minor))
    (bound : offset + (DLDS.NaturalDeduction.Tree.elim alpha beta major minor).nodeCount ≤ total)
    (wellFormed : (DLDS.NaturalDeduction.Tree.elim alpha beta major minor).wellFormedB = true)
    (state : BranchState fs.length (fs.length + total))
    (empty : IntervalEmpty fs offset
      (DLDS.NaturalDeduction.Tree.elim alpha beta major minor).nodeCount state)
    (majorSpec :
      let majorCovered := covered.elim_major
      let majorBound : offset + major.nodeCount ≤ total := by
        have full : offset + (major.nodeCount + minor.nodeCount + 1) ≤ total := by
          simpa [DLDS.NaturalDeduction.Tree.nodeCount, Nat.add_assoc] using bound
        have minorPositive := minor.nodeCount_pos
        omega
      let majorRoot := allocatedRoot fs total offset major.nodeCount
        major.nodeCount_pos majorBound
      let majorColumn := formulaColumnOf fs majorCovered.conclusion
      let majorResult := evalProgramList fs level state false
        (compileCertifiedFrom fs total offset major majorCovered majorBound)
      CompilerRunSpec fs total offset major state majorRoot majorColumn majorResult)
    (minorSpec :
      let majorCovered := covered.elim_major
      let minorCovered := covered.elim_minor
      let majorBound : offset + major.nodeCount ≤ total := by
        have full : offset + (major.nodeCount + minor.nodeCount + 1) ≤ total := by
          simpa [DLDS.NaturalDeduction.Tree.nodeCount, Nat.add_assoc] using bound
        have minorPositive := minor.nodeCount_pos
        omega
      let minorBound : offset + major.nodeCount + minor.nodeCount ≤ total := by
        have full : offset + (major.nodeCount + minor.nodeCount + 1) ≤ total := by
          simpa [DLDS.NaturalDeduction.Tree.nodeCount, Nat.add_assoc] using bound
        omega
      let majorProgram :=
        compileCertifiedFrom fs total offset major majorCovered majorBound
      let majorResult := evalProgramList fs level state false majorProgram
      let minorRoot := allocatedRoot fs total (offset + major.nodeCount)
        minor.nodeCount minor.nodeCount_pos minorBound
      let minorColumn := formulaColumnOf fs minorCovered.conclusion
      let minorResult := evalProgramList fs (level - majorProgram.length)
        majorResult.state false
        (compileCertifiedFrom fs total (offset + major.nodeCount) minor
          minorCovered minorBound)
      CompilerRunSpec fs total (offset + major.nodeCount) minor
        majorResult.state minorRoot minorColumn minorResult) :
    let root := allocatedRoot fs total offset
      (DLDS.NaturalDeduction.Tree.elim alpha beta major minor).nodeCount
      (DLDS.NaturalDeduction.Tree.elim alpha beta major minor).nodeCount_pos bound
    let column := formulaColumnOf fs covered.conclusion
    let result := evalProgramList fs level state false
      (compileCertifiedFrom fs total offset (.elim alpha beta major minor)
        covered bound)
    CompilerRunSpec fs total offset (.elim alpha beta major minor)
      state root column result := by
  simp only [DLDS.NaturalDeduction.Tree.wellFormedB, Bool.and_eq_true, beq_iff_eq] at wellFormed
  obtain ⟨⟨⟨majorWellFormed, minorWellFormed⟩, majorConclusion⟩,
    minorConclusion⟩ := wellFormed
  let majorCovered := covered.elim_major
  let minorCovered := covered.elim_minor
  have majorBound : offset + major.nodeCount ≤ total := by
    have full : offset + (major.nodeCount + minor.nodeCount + 1) ≤ total := by
      simpa [DLDS.NaturalDeduction.Tree.nodeCount, Nat.add_assoc] using bound
    have minorPositive := minor.nodeCount_pos
    omega
  have minorBound : offset + major.nodeCount + minor.nodeCount ≤ total := by
    have full : offset + (major.nodeCount + minor.nodeCount + 1) ≤ total := by
      simpa [DLDS.NaturalDeduction.Tree.nodeCount, Nat.add_assoc] using bound
    omega
  let majorRoot := allocatedRoot fs total offset major.nodeCount
    major.nodeCount_pos majorBound
  let minorRoot := allocatedRoot fs total (offset + major.nodeCount)
    minor.nodeCount minor.nodeCount_pos minorBound
  let root := allocatedRoot fs total offset
    (major.nodeCount + minor.nodeCount + 1) (by omega) (by
      simpa [DLDS.NaturalDeduction.Tree.nodeCount] using bound)
  let majorColumn := formulaColumnOf fs majorCovered.conclusion
  let minorColumn := formulaColumnOf fs minorCovered.conclusion
  let conclusionColumn := formulaColumnOf fs covered.elim_conclusion
  let majorProgram :=
    compileCertifiedFrom fs total offset major majorCovered majorBound
  let majorResult := evalProgramList fs level state false majorProgram
  let minorProgram :=
    compileCertifiedFrom fs total (offset + major.nodeCount) minor
      minorCovered minorBound
  let minorResult := evalProgramList fs (level - majorProgram.length)
    majorResult.state false minorProgram
  have mSpec : CompilerRunSpec fs total offset major state majorRoot
      majorColumn majorResult := by
    simpa [majorCovered, majorBound, majorRoot, majorColumn,
      majorProgram, majorResult] using majorSpec
  have nSpec : CompilerRunSpec fs total (offset + major.nodeCount) minor
      majorResult.state minorRoot minorColumn minorResult := by
    simpa [majorCovered, minorCovered, majorBound, minorBound, majorProgram,
      majorResult, minorRoot, minorColumn, minorProgram, minorResult] using minorSpec
  have majorRootInMajor :
      InAllocatedInterval fs offset major.nodeCount majorRoot := by
    constructor
    · change fs.length + offset ≤ fs.length + offset + major.nodeCount - 1
      have positive := major.nodeCount_pos
      omega
    · change fs.length + offset + major.nodeCount - 1 <
        fs.length + offset + major.nodeCount
      have positive := major.nodeCount_pos
      omega
  have minorRootInMinor : InAllocatedInterval fs (offset + major.nodeCount)
      minor.nodeCount minorRoot := by
    constructor
    · change fs.length + (offset + major.nodeCount) ≤
        fs.length + (offset + major.nodeCount) + minor.nodeCount - 1
      have positive := minor.nodeCount_pos
      omega
    · change fs.length + (offset + major.nodeCount) + minor.nodeCount - 1 <
        fs.length + (offset + major.nodeCount) + minor.nodeCount
      have positive := minor.nodeCount_pos
      omega
  have majorRootOutsideMinor :
      Not (InAllocatedInterval fs (offset + major.nodeCount)
        minor.nodeCount majorRoot) := by
    intro inside
    rcases inside with ⟨lower, upper⟩
    rcases majorRootInMajor with ⟨majorLower, majorUpper⟩
    omega
  have rootInFull : InAllocatedInterval fs offset
      (major.nodeCount + minor.nodeCount + 1) root := by
    constructor <;> simp [root, allocatedRoot]
  have rootOutsideMajor :
      Not (InAllocatedInterval fs offset major.nodeCount root) := by
    intro inside
    rcases inside with ⟨lower, upper⟩
    simp [root, allocatedRoot] at upper
  have rootOutsideMinor :
      Not (InAllocatedInterval fs (offset + major.nodeCount)
        minor.nodeCount root) := by
    intro inside
    rcases inside with ⟨lower, upper⟩
    simp [root, allocatedRoot] at upper
    omega
  have rootEmptyBefore : state root = none := by
    apply empty root
    simpa [DLDS.NaturalDeduction.Tree.nodeCount] using rootInFull
  have rootEmptyAfterMajor : majorResult.state root = none :=
    (mSpec.frame root rootOutsideMajor).2 rootEmptyBefore
  have rootEmpty : minorResult.state root = none :=
    (nSpec.frame root rootOutsideMinor).2 rootEmptyAfterMajor
  have majorRootCarries : CarriesAt fs minorResult.state majorRoot majorColumn major :=
    (nSpec.frame majorRoot majorRootOutsideMinor).1 majorColumn major mSpec.root
  have majorMinorNe : majorRoot ≠ minorRoot := by
    intro equal
    have values := Fin.val_eq_of_eq equal
    rcases majorRootInMajor with ⟨majorLower, majorUpper⟩
    rcases minorRootInMinor with ⟨minorLower, minorUpper⟩
    omega
  have majorRootNe : majorRoot ≠ root := by
    intro equal
    apply rootOutsideMajor
    rw [← equal]
    exact majorRootInMajor
  have minorRootNe : minorRoot ≠ root := by
    intro equal
    apply rootOutsideMinor
    rw [← equal]
    exact minorRootInMinor
  have majorFormula : fs.get majorColumn = alpha >> beta := by
    rw [get_formulaColumnOf fs majorCovered.conclusion]
    exact majorConclusion
  have minorFormula : fs.get minorColumn = alpha := by
    rw [get_formulaColumnOf fs minorCovered.conclusion]
    exact minorConclusion
  have conclusionFormula : fs.get conclusionColumn = beta :=
    get_formulaColumnOf fs covered.elim_conclusion
  let step := executeInstruction fs
    (level - (majorProgram ++ minorProgram).length - 1) minorResult.state
    (.elim majorRoot minorRoot root conclusionColumn)
  let final : EvalResult fs.length (fs.length + total) :=
    { state := step.state, error := step.error }
  have stepSpec := executeElim_spec fs minorResult.state majorRoot minorRoot root
    majorColumn minorColumn conclusionColumn alpha beta major minor majorMinorNe
    majorRootNe minorRootNe majorRootCarries nSpec.root rootEmpty majorFormula
    minorFormula conclusionFormula
    (level := level - (majorProgram ++ minorProgram).length - 1)
  have prefixEq : evalProgramList fs level state false
      (majorProgram ++ minorProgram) = minorResult := by
    rw [evalProgramList_append]
    simp [majorResult, mSpec.noError, minorResult]
  have resultEq :
      evalProgramList fs level state false
        (compileCertifiedFrom fs total offset (.elim alpha beta major minor)
          covered bound) = final := by
    rw [show compileCertifiedFrom fs total offset (.elim alpha beta major minor)
        covered bound = (majorProgram ++ minorProgram) ++
          [.elim majorRoot minorRoot root conclusionColumn] by
      simp only [compileCertifiedFrom]
      rfl]
    rw [evalProgramList_append, prefixEq]
    simp [nSpec.noError, evalProgramList, step, final]
  rw [resultEq]
  refine {
    noError := stepSpec.1
    root := ?_
    cleared := ?_
    frame := ?_ }
  · change CarriesAt fs step.state root conclusionColumn
      (.elim alpha beta major minor)
    exact stepSpec.2.1
  · intro carrier inFull notRoot
    by_cases isMajorRoot : carrier = majorRoot
    · subst carrier
      exact stepSpec.2.2.1
    · by_cases isMinorRoot : carrier = minorRoot
      · subst carrier
        exact stepSpec.2.2.2.1
      · have beforeStepEmpty : minorResult.state carrier = none := by
          by_cases inMajor : InAllocatedInterval fs offset major.nodeCount carrier
          · have afterMajorEmpty := mSpec.cleared carrier inMajor isMajorRoot
            have outsideMinor : Not (InAllocatedInterval fs
                (offset + major.nodeCount) minor.nodeCount carrier) := by
              intro inside
              rcases inMajor with ⟨majorLower, majorUpper⟩
              rcases inside with ⟨minorLower, minorUpper⟩
              omega
            exact (nSpec.frame carrier outsideMinor).2 afterMajorEmpty
          · have inMinor : InAllocatedInterval fs (offset + major.nodeCount)
                minor.nodeCount carrier := by
              rcases inFull with ⟨lower, upper⟩
              constructor
              · by_contra below
                push_neg at below
                apply inMajor
                exact ⟨lower, by omega⟩
              · have notLast : carrier.val ≠ root.val := by
                  intro values
                  exact notRoot (Fin.ext values)
                simp [root, allocatedRoot,
                  DLDS.NaturalDeduction.Tree.nodeCount] at upper notLast ⊢
                have majorPositive := major.nodeCount_pos
                have minorPositive := minor.nodeCount_pos
                omega
            exact nSpec.cleared carrier inMinor isMinorRoot
        exact (stepSpec.2.2.2.2 carrier isMajorRoot isMinorRoot notRoot).2
          beforeStepEmpty
  · intro carrier outsideFull
    have outsideMajor : Not (InAllocatedInterval fs offset major.nodeCount carrier) := by
      intro inside
      apply outsideFull
      rcases inside with ⟨lower, upper⟩
      change InAllocatedInterval fs offset
        (major.nodeCount + minor.nodeCount + 1) carrier
      exact ⟨lower, by omega⟩
    have outsideMinor : Not (InAllocatedInterval fs (offset + major.nodeCount)
        minor.nodeCount carrier) := by
      intro inside
      apply outsideFull
      rcases inside with ⟨lower, upper⟩
      change InAllocatedInterval fs offset
        (major.nodeCount + minor.nodeCount + 1) carrier
      exact ⟨by omega, by omega⟩
    have notMajorRoot : carrier ≠ majorRoot := by
      intro equal
      apply outsideFull
      subst carrier
      rcases majorRootInMajor with ⟨lower, upper⟩
      change InAllocatedInterval fs offset
        (major.nodeCount + minor.nodeCount + 1) majorRoot
      exact ⟨lower, by omega⟩
    have notMinorRoot : carrier ≠ minorRoot := by
      intro equal
      apply outsideFull
      subst carrier
      rcases minorRootInMinor with ⟨lower, upper⟩
      change InAllocatedInterval fs offset
        (major.nodeCount + minor.nodeCount + 1) minorRoot
      exact ⟨by omega, by omega⟩
    have notRoot : carrier ≠ root := by
      intro equal
      apply outsideFull
      subst carrier
      simpa [DLDS.NaturalDeduction.Tree.nodeCount] using rootInFull
    have firstPreserved := mSpec.frame carrier outsideMajor
    have secondPreserved := nSpec.frame carrier outsideMinor
    have thirdPreserved :=
      stepSpec.2.2.2.2 carrier notMajorRoot notMinorRoot notRoot
    constructor
    · intro column tree carries
      exact thirdPreserved.1 column tree
        (secondPreserved.1 column tree
          (firstPreserved.1 column tree carries))
    · intro wasEmpty
      exact thirdPreserved.2 (secondPreserved.2 (firstPreserved.2 wasEmpty))

theorem sourcesReady_of_frame (fs : List Formula) (total offset count : Nat)
    {before after : BranchState fs.length (fs.length + total)}
    (sources : SourcesReady fs total before)
    (frame : FramePreserved fs offset count before after) :
    SourcesReady fs total after := by
  intro column
  have outside : Not (InAllocatedInterval fs offset count
      (liftFormulaCarrier fs total column)) := by
    intro inside
    rcases inside with ⟨lower, upper⟩
    simp [liftFormulaCarrier] at lower
    omega
  exact (frame _ outside).1 column (.hyp (fs.get column)) (sources column)

theorem compileCertifiedFrom_correct
    (fs : List Formula) (total offset level : Nat)
    (tree : DLDS.NaturalDeduction.Tree) (covered : FormulaCovered fs tree)
    (bound : offset + tree.nodeCount ≤ total)
    (wellFormed : tree.wellFormedB = true)
    (state : BranchState fs.length (fs.length + total))
    (sources : SourcesReady fs total state)
    (empty : IntervalEmpty fs offset tree.nodeCount state) :
    let root := allocatedRoot fs total offset tree.nodeCount
      tree.nodeCount_pos bound
    let column := formulaColumnOf fs covered.conclusion
    let result := evalProgramList fs level state false
      (compileCertifiedFrom fs total offset tree covered bound)
    CompilerRunSpec fs total offset tree state root column result := by
  induction tree generalizing total offset level state with
  | hyp formula =>
      exact compileCertified_hyp_correct fs total offset level formula covered
        bound state sources empty
  | intro alpha beta premise ih =>
      have wellFormed' := wellFormed
      simp only [DLDS.NaturalDeduction.Tree.wellFormedB, Bool.and_eq_true, beq_iff_eq] at wellFormed'
      obtain ⟨premiseWellFormed, premiseConclusion⟩ := wellFormed'
      let premiseCovered := covered.intro_premise
      have premiseBound : offset + premise.nodeCount ≤ total := by
        have full : offset + (premise.nodeCount + 1) ≤ total := by
          simpa [DLDS.NaturalDeduction.Tree.nodeCount] using bound
        omega
      have premiseEmpty : IntervalEmpty fs offset premise.nodeCount state := by
        intro carrier inside
        apply empty carrier
        rcases inside with ⟨lower, upper⟩
        constructor
        · exact lower
        · simpa [DLDS.NaturalDeduction.Tree.nodeCount] using
            (show carrier.val < fs.length + offset + (premise.nodeCount + 1) by
              omega)
      have premiseSpec := ih total offset level premiseCovered premiseBound
        premiseWellFormed state sources premiseEmpty
      exact compileCertified_intro_of_premise_correct fs total offset level
        alpha beta premise covered bound wellFormed state empty premiseSpec
  | elim alpha beta major minor ihMajor ihMinor =>
      have wellFormed' := wellFormed
      simp only [DLDS.NaturalDeduction.Tree.wellFormedB, Bool.and_eq_true, beq_iff_eq] at wellFormed'
      obtain ⟨⟨⟨majorWellFormed, minorWellFormed⟩, majorConclusion⟩,
        minorConclusion⟩ := wellFormed'
      let majorCovered := covered.elim_major
      let minorCovered := covered.elim_minor
      have majorBound : offset + major.nodeCount ≤ total := by
        have full : offset + (major.nodeCount + minor.nodeCount + 1) ≤ total := by
          simpa [DLDS.NaturalDeduction.Tree.nodeCount, Nat.add_assoc] using bound
        have minorPositive := minor.nodeCount_pos
        omega
      have minorBound : offset + major.nodeCount + minor.nodeCount ≤ total := by
        have full : offset + (major.nodeCount + minor.nodeCount + 1) ≤ total := by
          simpa [DLDS.NaturalDeduction.Tree.nodeCount, Nat.add_assoc] using bound
        omega
      have majorEmpty : IntervalEmpty fs offset major.nodeCount state := by
        intro carrier inside
        apply empty carrier
        rcases inside with ⟨lower, upper⟩
        change InAllocatedInterval fs offset
          (major.nodeCount + minor.nodeCount + 1) carrier
        exact ⟨lower, by omega⟩
      have majorSpec := ihMajor total offset level majorCovered majorBound
        majorWellFormed state sources majorEmpty
      let majorProgram :=
        compileCertifiedFrom fs total offset major majorCovered majorBound
      let majorResult := evalProgramList fs level state false majorProgram
      have mSpec : CompilerRunSpec fs total offset major state
          (allocatedRoot fs total offset major.nodeCount
            major.nodeCount_pos majorBound)
          (formulaColumnOf fs majorCovered.conclusion) majorResult := by
        simpa [majorCovered, majorBound, majorProgram, majorResult] using majorSpec
      have sourcesAfterMajor : SourcesReady fs total majorResult.state :=
        sourcesReady_of_frame fs total offset major.nodeCount sources mSpec.frame
      have minorEmpty : IntervalEmpty fs (offset + major.nodeCount)
          minor.nodeCount majorResult.state := by
        intro carrier insideMinor
        have outsideMajor : Not (InAllocatedInterval fs offset
            major.nodeCount carrier) := by
          intro insideMajor
          rcases insideMajor with ⟨majorLower, majorUpper⟩
          rcases insideMinor with ⟨minorLower, minorUpper⟩
          omega
        apply (mSpec.frame carrier outsideMajor).2
        apply empty carrier
        rcases insideMinor with ⟨lower, upper⟩
        change InAllocatedInterval fs offset
          (major.nodeCount + minor.nodeCount + 1) carrier
        exact ⟨by omega, by omega⟩
      have minorSpec := ihMinor total (offset + major.nodeCount)
        (level - majorProgram.length) minorCovered minorBound minorWellFormed
        majorResult.state sourcesAfterMajor minorEmpty
      exact compileCertified_elim_of_children_correct fs total offset level
        alpha beta major minor covered bound wellFormed state empty majorSpec
        (by simpa [majorCovered, minorCovered, majorBound, minorBound,
          majorProgram, majorResult] using minorSpec)

theorem NDTree.height_le_nodeCount (tree : DLDS.NaturalDeduction.Tree) :
    tree.height ≤ tree.nodeCount := by
  induction tree with
  | hyp formula => simp [DLDS.NaturalDeduction.Tree.height, DLDS.NaturalDeduction.Tree.nodeCount]
  | intro alpha beta premise ih =>
      simp [DLDS.NaturalDeduction.Tree.height, DLDS.NaturalDeduction.Tree.nodeCount, ih]
  | elim alpha beta major minor ihMajor ihMinor =>
      simp only [DLDS.NaturalDeduction.Tree.height, DLDS.NaturalDeduction.Tree.nodeCount]
      have hmax : max major.height minor.height ≤
          major.nodeCount + minor.nodeCount :=
        Nat.max_le.mpr ⟨by omega, by omega⟩
      omega

theorem FormulaCovered.dependencies {fs : List Formula} {tree : DLDS.NaturalDeduction.Tree}
    (covered : FormulaCovered fs tree) :
    forall formula, formula ∈ tree.dependencies -> formula ∈ fs := by
  induction tree with
  | hyp hypothesis =>
      intro formula member
      simp only [DLDS.NaturalDeduction.Tree.dependencies, List.mem_singleton] at member
      subst formula
      exact covered.hyp
  | intro alpha beta premise ih =>
      intro formula member
      simp only [DLDS.NaturalDeduction.Tree.dependencies, List.mem_eraseDups, List.mem_filter] at member
      exact ih covered.intro_premise formula member.1
  | elim alpha beta major minor ihMajor ihMinor =>
      intro formula member
      simp only [DLDS.NaturalDeduction.Tree.dependencies, List.mem_eraseDups, List.mem_append] at member
      rcases member with inMajor | inMinor
      · exact ihMajor covered.elim_major formula inMajor
      · exact ihMinor covered.elim_minor formula inMinor

theorem dependencySupportedB_of_covered (fs : List Formula) (tree : DLDS.NaturalDeduction.Tree)
    (covered : FormulaCovered fs tree) :
    dependencySupportedB fs tree = true := by
  rw [dependencySupportedB, List.all_eq_true]
  intro formula member
  simpa using covered.dependencies formula member

theorem tokenAcceptsB_mkToken (fs : List Formula) (tree : DLDS.NaturalDeduction.Tree)
    (covered : FormulaCovered fs tree)
    (wellFormed : tree.wellFormedB = true)
    (closed : tree.dependencies = [])
    {K : Nat} (carrier : Fin K) (column : Fin fs.length)
    (columnFormula : fs.get column = tree.conclusion)
    (level height : Nat) (heightBound : tree.height ≤ height) :
    tokenAcceptsB fs tree.conclusion height
      (mkToken fs carrier column level tree) = true := by
  have supported := dependencySupportedB_of_covered fs tree covered
  simp only [tokenAcceptsB, tokenValidB, mkToken]
  rw [wellFormed, columnFormula, supported, closed]
  simp [depVector_nil_eq_replicate, List.Vector.replicate, heightBound]

theorem mem_liveTokens_of_state_eq {n K : Nat}
    (state : BranchState n K) (carrier : Fin K) (token : BranchToken n K)
    (atCarrier : state carrier = some token) : token ∈ liveTokens state := by
  simp only [liveTokens, List.mem_filterMap]
  exact ⟨carrier, by simp, atCarrier⟩

/-- Top-level compiler correctness for the exact finite resource allocation:
`tree.nodeCount` rows and `fs.length + tree.nodeCount` carriers. -/
theorem encodeCertifiedNDTree_correct
    (fs : List Formula) (tree : DLDS.NaturalDeduction.Tree)
    (covered : FormulaCovered fs tree)
    (wellFormed : tree.wellFormedB = true) :
    let root := allocatedRoot fs tree.nodeCount 0 tree.nodeCount
      tree.nodeCount_pos (by simp)
    let column := formulaColumnOf fs covered.conclusion
    let result := evalOccurrence fs tree.nodeCount
      (fs.length + tree.nodeCount) (encodeCertifiedNDTree fs tree covered)
    CompilerRunSpec fs tree.nodeCount 0 tree
      (initialState fs (fs.length + tree.nodeCount) tree.nodeCount)
      root column result := by
  have spec := compileCertifiedFrom_correct fs tree.nodeCount 0 tree.nodeCount
    tree covered (by simp) wellFormed
    (initialState fs (fs.length + tree.nodeCount) tree.nodeCount)
    (initial_sources_ready fs tree.nodeCount tree.nodeCount)
    (initial_interval_empty fs tree.nodeCount 0 tree.nodeCount tree.nodeCount)
  simpa [compileCertified, evalOccurrence] using spec

theorem occurrenceMarked_complete
    (fs : List Formula) (tree : DLDS.NaturalDeduction.Tree)
    (covered : FormulaCovered fs tree)
    (wellFormed : tree.wellFormedB = true)
    (closed : tree.dependencies = []) :
    occurrenceMarkedB fs tree.conclusion tree.nodeCount
      (fs.length + tree.nodeCount) (encodeCertifiedNDTree fs tree covered) = true := by
  let root := allocatedRoot fs tree.nodeCount 0 tree.nodeCount
    tree.nodeCount_pos (by simp)
  let column := formulaColumnOf fs covered.conclusion
  let result := evalOccurrence fs tree.nodeCount
    (fs.length + tree.nodeCount) (encodeCertifiedNDTree fs tree covered)
  have spec : CompilerRunSpec fs tree.nodeCount 0 tree
      (initialState fs (fs.length + tree.nodeCount) tree.nodeCount)
      root column result := by
    simpa [root, column, result] using
      encodeCertifiedNDTree_correct fs tree covered wellFormed
  obtain ⟨tokenLevel, rootAt⟩ := spec.root
  let token := mkToken fs root column tokenLevel tree
  have tokenMem : token ∈ liveTokens result.state :=
    mem_liveTokens_of_state_eq result.state root token rootAt
  have columnFormula : fs.get column = tree.conclusion := by
    exact get_formulaColumnOf fs covered.conclusion
  have accepts : tokenAcceptsB fs tree.conclusion tree.nodeCount token = true :=
    tokenAcceptsB_mkToken fs tree covered wellFormed closed root column
      columnFormula tokenLevel tree.nodeCount
        (DLDS.Flow.Semantic.BranchingGrid.NDTree.height_le_nodeCount tree)
  have found : (acceptedToken? fs tree.conclusion tree.nodeCount
      result.state).isSome = true := by
    unfold acceptedToken?
    rw [List.find?_isSome]
    exact ⟨token, tokenMem, accepts⟩
  simp [occurrenceMarkedB, result, spec.noError, found]


/-- Every proof in the repository's ordinary implicational `DLDS.NaturalDeduction.Derives` system
has a finite `DLDS.NaturalDeduction.Tree` whose computed dependencies are contained in its proof
context.  This closes the small representation gap between the inductive ND
judgment and the executable compiler's tree input. -/
theorem derives_has_finite_tree {context : List Formula} {goal : Formula}
    (derivation : DLDS.NaturalDeduction.Derives context goal) :
    ∃ tree : DLDS.NaturalDeduction.Tree,
      tree.wellFormedB = true ∧
      tree.conclusion = goal ∧
      (∀ formula, formula ∈ tree.dependencies -> formula ∈ context) := by
  induction derivation with
  | @hyp context formula member =>
      refine ⟨.hyp formula, by simp [DLDS.NaturalDeduction.Tree.wellFormedB], rfl, ?_⟩
      intro other dependency
      simpa [DLDS.NaturalDeduction.Tree.dependencies] using (show other = formula from by
        simpa [DLDS.NaturalDeduction.Tree.dependencies] using dependency) ▸ member
  | @intro context alpha beta premise ih =>
      obtain ⟨premiseTree, premiseWellFormed, premiseConclusion,
        premiseSupport⟩ := ih
      refine ⟨.intro alpha beta premiseTree, ?_, rfl, ?_⟩
      · simp [DLDS.NaturalDeduction.Tree.wellFormedB, premiseWellFormed, premiseConclusion]
      · intro formula dependency
        simp only [DLDS.NaturalDeduction.Tree.dependencies, List.mem_eraseDups,
          List.mem_filter] at dependency
        have inExtended := premiseSupport formula dependency.1
        simp only [List.mem_cons] at inExtended
        rcases inExtended with equal | inContext
        · subst formula
          simp at dependency
        · exact inContext
  | @elim context alpha beta major minor ihMajor ihMinor =>
      obtain ⟨majorTree, majorWellFormed, majorConclusion, majorSupport⟩ :=
        ihMajor
      obtain ⟨minorTree, minorWellFormed, minorConclusion, minorSupport⟩ :=
        ihMinor
      refine ⟨.elim alpha beta majorTree minorTree, ?_, rfl, ?_⟩
      · simp [DLDS.NaturalDeduction.Tree.wellFormedB, majorWellFormed, minorWellFormed,
          majorConclusion, minorConclusion]
      · intro formula dependency
        simp only [DLDS.NaturalDeduction.Tree.dependencies, List.mem_eraseDups,
          List.mem_append] at dependency
        rcases dependency with inMajor | inMinor
        · exact majorSupport formula inMajor
        · exact minorSupport formula inMinor

/-- Unbounded proof-search equivalence. The forward direction chooses the finite formula universe consisting of the constructor formulas of the derived tree and then uses the exact `nodeCount` compiler bounds. -/
theorem _root_.DLDS.ProofSearch.derivable_iff_marked (goal : Formula) :
    DLDS.NaturalDeduction.Derives [] goal ↔
      ∃ (fs : List Formula) (height K : Nat)
        (assignment : OccurrenceAssignment fs.length height K),
        occurrenceMarkedB fs goal height K assignment = true := by
  constructor
  · intro derivation
    obtain ⟨tree, wellFormed, conclusion, support⟩ :=
      derives_has_finite_tree derivation
    have closed : tree.dependencies = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro formula member
      have impossible := support formula member
      simp at impossible
    let fs := tree.formulas
    have covered : FormulaCovered fs tree := by
      intro formula member
      exact member
    refine ⟨fs, tree.nodeCount, fs.length + tree.nodeCount,
      encodeCertifiedNDTree fs tree covered, ?_⟩
    simpa [conclusion] using
      occurrenceMarked_complete fs tree covered wellFormed closed
  · rintro ⟨fs, height, K, assignment, marked⟩
    exact occurrenceMarked_sound fs goal height K assignment marked


end BranchingGrid
end DLDS.Flow.Semantic
