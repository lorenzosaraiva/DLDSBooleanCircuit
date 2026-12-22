import DLDS.Flow.ProfileBounds.FailureCylinderRobustness
import DLDS.ProofSearch.GridSearch.BinaryCircuit


namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic.BranchingGrid DLDS.Search.Circuit DLDS.Search.Circuit.Shared

def takeBits {L : Nat} (bits : Fin L → Bool) (p : Nat) (bound : p ≤ L) : Fin p → Bool :=
  fun i => bits ⟨i.val,i.isLt.trans_le bound⟩

abbrev BitCylinder {L : Nat} (bits : Fin L → Bool) (p : Nat) (bound : p ≤ L) :=
  { other : Fin L → Bool // takeBits other p bound = takeBits bits p bound }

def fillBitSuffix {L p : Nat} (bits : Fin L → Bool) (bound : p ≤ L)
    (suffix : Fin (L-p) → Bool) : Fin L → Bool :=
  fun i => if before : i.val < p then bits i
    else suffix ⟨i.val-p,by have := i.isLt; omega⟩

theorem fillBitSuffix_prefix {L p : Nat} (bits : Fin L → Bool) (bound : p ≤ L)
    (suffix : Fin (L-p) → Bool) :
    takeBits (fillBitSuffix bits bound suffix) p bound = takeBits bits p bound := by
  funext i
  simp [takeBits,fillBitSuffix,i.isLt]

def bitCylinderEquiv {L : Nat} (bits : Fin L → Bool) (p : Nat) (bound : p ≤ L) :
    BitCylinder bits p bound ≃ (Fin (L-p) → Bool) where
  toFun other := fun i => other.val (suffixRow bound i)
  invFun suffix := ⟨fillBitSuffix bits bound suffix,fillBitSuffix_prefix bits bound suffix⟩
  left_inv other := by
    apply Subtype.ext
    funext i
    simp only [fillBitSuffix]
    split
    · rename_i before
      exact (congrFun other.property (⟨i.val,before⟩ : Fin p)).symm
    · apply congrArg other.val
      apply Fin.ext
      simp only [suffixRow]
      omega
  right_inv suffix := by
    funext i
    simp [fillBitSuffix,suffixRow]

theorem bitCylinder_card {L : Nat} (bits : Fin L → Bool) (p : Nat) (bound : p ≤ L) :
    Fintype.card (BitCylinder bits p bound) = 2^(L-p) := by
  rw [Fintype.card_congr (bitCylinderEquiv bits p bound)]
  simp

theorem binaryDecode_agree {n h K j : Nat} (bound : j ≤ h) (a b : BinaryRegister n h K)
    (agree : takeBits b (j*binaryRowWidth n K) (Nat.mul_le_mul_right _ bound) =
      takeBits a (j*binaryRowWidth n K) (Nat.mul_le_mul_right _ bound)) :
    takeAssignment (binaryDecode b) j bound = takeAssignment (binaryDecode a) j bound := by
  funext row
  unfold takeAssignment binaryDecode
  congr 3
  funext col
  have earlier : col.val+binaryRowWidth n K*row.val < j*binaryRowWidth n K := by
    have := col.isLt
    have := row.isLt
    nlinarith
  exact congrFun agree ⟨col.val+binaryRowWidth n K*row.val,earlier⟩

theorem binary_flip_agree (fs : List Formula) (goal : Formula) (h K j : Nat)
    (bound : j ≤ h) (a b : BinaryRegister fs.length h K)
    (marked : occurrenceMarkedB fs goal j K (takeAssignment (binaryDecode a) j bound) = true)
    (agree : takeBits b (j*binaryRowWidth fs.length K) (Nat.mul_le_mul_right _ bound) =
      takeBits a (j*binaryRowWidth fs.length K) (Nat.mul_le_mul_right _ bound)) :
    eval (binaryPrefixCircuit fs goal h K) (binaryInputBits b)
      (binaryPrefixProgram fs goal h K).target = true := by
  rw [binary_input]
  exact prefixMarked_agree fs goal h K j bound (binaryDecode a) (binaryDecode b)
    marked (binaryDecode_agree bound a b agree)

abbrev BinaryFlippingRegisters (fs : List Formula) (goal : Formula) (h K : Nat) :=
  { bits : BinaryRegister fs.length h K //
    eval (binaryPrefixCircuit fs goal h K) (binaryInputBits bits)
      (binaryPrefixProgram fs goal h K).target = true }


theorem binary_flip_card_lower (fs : List Formula) (goal : Formula) (h K j : Nat)
    (bound : j ≤ h) (bits : BinaryRegister fs.length h K)
    (marked : occurrenceMarkedB fs goal j K (takeAssignment (binaryDecode bits) j bound) = true) :
    2^(binaryRowWidth fs.length K*(h-j)) ≤ Fintype.card (BinaryFlippingRegisters fs goal h K) := by
  let embed : BitCylinder bits (j*binaryRowWidth fs.length K) (Nat.mul_le_mul_right _ bound) →
      BinaryFlippingRegisters fs goal h K :=
    fun b => ⟨b.val,binary_flip_agree fs goal h K j bound bits b.val marked b.property⟩
  have injective : Function.Injective embed := by
    intro b c equal
    exact Subtype.ext (congrArg (fun x : BinaryFlippingRegisters fs goal h K => x.val) equal)
  have inequality := Fintype.card_le_of_injective embed injective
  rw [bitCylinder_card] at inequality
  simpa only [binaryWidth,← Nat.mul_sub_right_distrib,Nat.mul_comm] using inequality

theorem tree_binary_density (tree : DLDS.NaturalDeduction.Tree)
    (wf : tree.wellFormedB = true) (closed : tree.dependencies = []) (h : Nat)
    (bound : tree.nodeCount ≤ h) :
    2^(binaryRowWidth tree.formulas.length (tree.formulas.length+tree.nodeCount)*(h-tree.nodeCount)) ≤
      Fintype.card (BinaryFlippingRegisters tree.formulas tree.conclusion h
        (tree.formulas.length+tree.nodeCount)) := by
  let a := encodeCertifiedNDTree tree.formulas tree
    (DLDS.Flow.FlowBranchingGridBridge.treeFormulaCoverage tree)
  apply binary_flip_card_lower tree.formulas tree.conclusion h
    (tree.formulas.length+tree.nodeCount) tree.nodeCount bound (binaryEncode (padAssignment a h bound))
  rw [binaryDecode_encode,take_padAssignment]
  exact occurrenceMarked_complete tree.formulas tree
    (DLDS.Flow.FlowBranchingGridBridge.treeFormulaCoverage tree) wf closed

/-- For a closed derivation, gives a well-formed tree and a lower bound on marked binary registers for each row count at least its node count. -/
theorem _root_.DLDS.ProofSearch.marked_density (goal : Formula)
    (derivation : DLDS.NaturalDeduction.Derives [] goal) :
    ∃ tree : DLDS.NaturalDeduction.Tree,
      tree.wellFormedB = true ∧ tree.conclusion = goal ∧ tree.dependencies = [] ∧
      ∀ h, tree.nodeCount ≤ h →
        2^(binaryRowWidth tree.formulas.length (tree.formulas.length+tree.nodeCount)*(h-tree.nodeCount)) ≤
          Fintype.card (BinaryFlippingRegisters tree.formulas goal h
            (tree.formulas.length+tree.nodeCount)) := by
  obtain ⟨tree,wf,conclusion,closed,_⟩ := prefixMarked_dimensions goal derivation
  refine ⟨tree,wf,conclusion,closed,?_⟩
  intro h bound
  rw [← conclusion]
  exact tree_binary_density tree wf closed h bound
end DLDS.ProofSearch.GridSearch
