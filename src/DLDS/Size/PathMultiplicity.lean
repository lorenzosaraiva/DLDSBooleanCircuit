import DLDS.Size.WordSlots
import DLDS.Compression.ContractionScan.RouteBounds
import Mathlib.Data.Fintype.Pi

namespace DLDS.Size.AncestralWords
open ColouredGraphSize GraphSymbolSize CompactProof

private theorem record_of_word {g : Graph} {u v w} (hw : w ∈ pathsAt g u v) :
    ∃ a ∈ g.PATHS, a.START = u ∧ a.END = v ∧ a.COLOURS = w := by
  obtain ⟨a, ha, eq⟩ := Finset.mem_image.mp hw
  obtain ⟨hm, hs, he⟩ := Finset.mem_filter.mp ha
  exact ⟨a,List.mem_toFinset.mp hm,hs,he,eq⟩

/-- At each endpoint pair, padding the word to the longest record gives an injection
into the independent letter choices at the receiving vertex. -/
theorem path_multiplicity_slots (g : Graph) : PathMultiplicity g (endpointSlotBound g) := by
  classical
  intro u v
  by_cases ne : (pathsAt g u v).Nonempty
  · let F := pathsAt g u v
    let encode (w : F) (i : Fin (wmax g)) : slotLetters g v i.val :=
      ⟨w.val[i.val]?, by
        obtain ⟨a,ha,_,he,hw⟩ := record_of_word w.property
        exact List.mem_toFinset.mpr (List.mem_map.mpr
          ⟨a,List.mem_filter.mpr ⟨ha,by simpa using he⟩,by simp [hw]⟩)⟩
    have length (w : F) : w.val.length ≤ wmax g := by
      obtain ⟨a,ha,_,_,hw⟩ := record_of_word w.property
      exact hw ▸ word_le g a ha
    have inj : Function.Injective encode := by
      intro a b eq
      apply Subtype.ext
      apply List.ext_getElem?
      intro i
      by_cases hi : i < wmax g
      · exact congrArg Subtype.val (congrFun eq ⟨i,hi⟩)
      · exact (List.getElem?_eq_none ((length a).trans (Nat.le_of_not_gt hi))).trans
          (List.getElem?_eq_none ((length b).trans (Nat.le_of_not_gt hi))).symm
    have bound : F.card ≤ slotProduct g v := by
      simpa [slotProduct,Fintype.card_pi] using Fintype.card_le_of_injective encode inj
    obtain ⟨w,hw⟩ := ne
    obtain ⟨a,ha,_,he,_⟩ := record_of_word hw
    exact bound.trans (Finset.le_sup (f:=slotProduct g) (List.mem_toFinset.mpr
      (List.mem_map.mpr ⟨a,ha,he⟩)))
  · simp [Finset.not_nonempty_iff_eq_empty.mp ne]

private theorem alphabet_bound (g : Graph) (cap len : Nat) (letters : wordColours g cap)
    (lengths : lengthLimit g len) : PathMultiplicity g ((cap+2)^len) := by
  intro u v
  have sub : pathsAt g u v ⊆ wordsUpTo (cap+1) len := by
    intro w hw
    obtain ⟨a,ha,_,_,rfl⟩ := record_of_word hw
    exact words_member _ _ _ (lengths a ha) (fun c hc => Nat.lt_succ_of_le (letters a ha c hc))
  exact (Finset.card_le_card sub).trans (words_card (cap+1) len)

private theorem rewrite_letters {g : Graph} {cap : Nat} (edges : DLDS.Flow.Compact.Colours g cap)
    (words : wordColours g cap) : wordColours (rewriteColours g) cap := by
  have changed (e : Deduction) (he : e ∈ g.EDGES) : (ColourClasses.rewriteEdge g e).COLOUR ≤ cap := by
    have incl : e.COLOUR ∈ ColourClasses.classColours g e.START (ColourClasses.key e) :=
      List.mem_map.mpr ⟨e,List.mem_filter.mpr ⟨he,by simp⟩,rfl⟩
    exact (List.min?_getD_le_of_mem incl).trans (edges e he)
  intro b hb c hc
  change b ∈ (g.PATHS.flatMap (DLDS.Compression.Ancestry.carry g (ColourClasses.rewriteEdge g) id)).eraseDups at hb
  obtain ⟨a,ha,hin⟩ := List.mem_flatMap.mp (List.mem_eraseDups.mp hb)
  obtain ⟨w,hw,rfl⟩ := List.mem_map.mp hin
  change c ∈ w at hc
  unfold DLDS.Compression.Ancestry.words at hw
  dsimp only at hw
  split at hw
  · cases List.mem_singleton.mp hw
    exact words a ha c hc
  · exact image_colours g _ cap changed _ _ _ _ hw c hc

theorem _root_.DLDS.Compression.compress_path_multiplicity_slots (t : DLDS.NaturalDeduction.Tree) :
    PathMultiplicity (DLDS.Compression.compress t) (endpointSlotBound (DLDS.Compression.compress t)) :=
  path_multiplicity_slots _

theorem _root_.DLDS.Compression.compress_path_multiplicity_bound (t : DLDS.NaturalDeduction.Tree) :
    PathMultiplicity (DLDS.Compression.compress t) ((2*t.nodeCount+2)^(2*t.nodeCount)) :=
  alphabet_bound _ _ _ (DLDS.Compression.ContractionScan.letter_limits t).2 (DLDS.Compression.ContractionScan.letter_limits t).1

open DLDS.Compression LabelContext in
/-- The original size hypotheses other than path multiplicity suffice. The supplied height bound
on rewritten words gives a smaller exponent than the unrestricted input-node estimate. -/
theorem _root_.DLDS.Compression.compress_size_of_word_height (t : DLDS.NaturalDeduction.Tree)
    (nodes : (compress t).NODES.length ≤ (t.height+1)*formulaCount t)
    (sources : ∀ e ∈ (compress t).EDGES, e.START ∈ (compress t).NODES)
    (targets : ∀ v ∈ (compress t).NODES, (targetsAt (compress t) v).card ≤ formulaCount t)
    (anc : ∀ a ∈ (rewriteColours (compress t)).PATHS, a.START ∈ (rewriteColours (compress t)).NODES ∧ a.END ∈ (rewriteColours (compress t)).NODES)
    (words : wmax (rewriteColours (compress t)) ≤ t.height) :
    graphSize (rewriteColours (compress t)) ≤ sizePolynomial (formulaCount t) t.height (contextWidth t)
      ((2*t.nodeCount+2)^t.height) := by
  have ec : DLDS.Flow.Compact.Colours (compress t) (2*t.nodeCount) := fun e he =>
    (ContractionScan.colour_budget t e he).trans (Nat.mul_le_mul_left _ (Nat.sub_le ..))
  apply compress_rewritten_size t _ nodes sources targets anc words
  exact alphabet_bound _ _ _ (rewrite_letters ec (ContractionScan.letter_limits t).2)
    (fun a ha => (word_le _ a ha).trans words)

open DLDS.Compression LabelContext in
theorem _root_.DLDS.Compression.compress_size_of_input (t : DLDS.NaturalDeduction.Tree)
    (nodes : (compress t).NODES.length ≤ (t.height+1)*formulaCount t)
    (sources : ∀ e ∈ (compress t).EDGES, e.START ∈ (compress t).NODES)
    (targets : ∀ v ∈ (compress t).NODES, (targetsAt (compress t) v).card ≤ formulaCount t)
    (anc : ∀ a ∈ (rewriteColours (compress t)).PATHS, a.START ∈ (rewriteColours (compress t)).NODES ∧ a.END ∈ (rewriteColours (compress t)).NODES)
    (words : wmax (rewriteColours (compress t)) ≤ t.height) :
    graphSize (rewriteColours (compress t)) ≤ sizePolynomial (formulaCount t) t.height (contextWidth t)
      ((2*t.nodeCount+2)^(2*t.nodeCount)) := by
  have size := compress_size_of_word_height t nodes sources targets anc words
  apply size.trans
  have h := DLDS.Flow.Semantic.BranchingGrid.NDTree.height_le_nodeCount t
  have power := Nat.pow_le_pow_right (n := 2*t.nodeCount+2) (by omega) (show t.height ≤ 2*t.nodeCount by omega)
  unfold sizePolynomial
  exact Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ power)) _

end DLDS.Size.AncestralWords
