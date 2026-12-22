import DLDS.Encoding.DecodeFormula
import DLDS.Encoding.PackageBits

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Encoding.BitCost.Decode

variable {α β : Type} {c : Codec α}

def recordMeter (a : Meter c) (pack : β → α) (unpack : α → Option β)
    (inverse : ∀ x, unpack (pack x) = some x)
    (back : ∀ x y, unpack x = some y → pack y = x) : Meter (mapCodec c pack unpack inverse) :=
  mapMeter a pack unpack inverse back (fun _ => 16) (fun _ => 16) (by intros; rfl)

/-- Composes the natural-number, formula, Boolean and list decoding meters in the field order of the vertex codec. -/
def vertexMeter : Meter vertex := by
  unfold vertex
  refine recordMeter (pairMeter naturalMeter (pairMeter naturalMeter (pairMeter formulaMeter
    (pairMeter booleanMeter (pairMeter booleanMeter (listMeter naturalMeter natural_positive)))))) _ _ _ ?_
  rintro ⟨n,l,f,h,c,p⟩ v e
  cases e
  rfl
theorem vertex_positive : Positive vertex := by
  unfold vertex
  apply map_positive
  exact pair_positive_left _ _ natural_positive

/-- Combines the meters for the two endpoint vertices, edge colour and dependency list of a deduction. -/
def deductionMeter : Meter deduction := by
  unfold deduction
  refine recordMeter (pairMeter vertexMeter (pairMeter vertexMeter
    (pairMeter naturalMeter (listMeter formulaMeter formula_positive)))) _ _ _ ?_
  rintro ⟨s,t,c,d⟩ e h
  cases h
  rfl
theorem deduction_positive : Positive deduction := by
  unfold deduction
  apply map_positive
  exact pair_positive_left _ _ vertex_positive

/-- Combines the meters for the two endpoint vertices and colour word of an ancestral record. -/
def ancestorMeter : Meter ancestor := by
  unfold ancestor
  refine recordMeter (pairMeter vertexMeter (pairMeter vertexMeter
    (listMeter naturalMeter natural_positive))) _ _ _ ?_
  rintro ⟨s,t,w⟩ a h
  cases h
  rfl
theorem ancestor_positive : Positive ancestor := by
  unfold ancestor
  apply map_positive
  exact pair_positive_left _ _ vertex_positive

/-- Measures graph decoding by composing the list meters for vertices, deductions and ancestral records. -/
def graphMeter : Meter graph := by
  unfold graph
  refine recordMeter (pairMeter (listMeter vertexMeter vertex_positive)
    (pairMeter (listMeter deductionMeter deduction_positive)
      (listMeter ancestorMeter ancestor_positive))) _ _ _ ?_
  rintro ⟨ns,es,as'⟩ d h
  cases h
  rfl

/-- Combines the meters for the port vertex, colour and formula list of a use. -/
def useMeter : Meter use := by
  unfold use
  refine recordMeter (pairMeter vertexMeter (pairMeter naturalMeter
    (listMeter formulaMeter formula_positive))) _ _ _ ?_
  rintro ⟨p,c,l⟩ u h
  cases h
  rfl

/-- Combines the unit, vertex and colour-list meters for the two alternatives in the seed encoding. -/
def seedMeter : Meter seed := by
  unfold seed
  refine recordMeter (sumMeter unitMeter (pairMeter vertexMeter
    (listMeter naturalMeter natural_positive))) _ _ _ ?_
  rintro (⟨⟩ | ⟨v,w⟩) s h <;> cases h <;> rfl
theorem seed_positive : Positive seed := by
  unfold seed
  apply map_positive
  exact sum_positive _ _

/-- Composes tagged-sum, pair and list decoding meters for hypothesis, introduction and elimination productions. -/
def ruleMeter : Meter rule := by
  unfold rule
  refine recordMeter (sumMeter (listMeter seedMeter seed_positive)
    (sumMeter (pairMeter formulaMeter (pairMeter useMeter (listMeter seedMeter seed_positive)))
      (pairMeter useMeter (pairMeter useMeter (listMeter seedMeter seed_positive))))) _ _ _ ?_
  rintro (ss | (⟨a,u,ss⟩ | ⟨ma,mi,ss⟩)) p h <;> cases h <;> rfl

def entryMeter : Meter entry := pairMeter vertexMeter ruleMeter
theorem entry_positive : Positive entry := pair_positive_left _ _ vertex_positive
def productionListMeter : Meter productionList := listMeter entryMeter entry_positive
def routeMeter : Meter route := pairMeter (listMeter formulaMeter formula_positive)
  (listMeter naturalMeter natural_positive)
theorem route_positive : Positive route := pair_positive_left _ _ (list_positive _)
def rowMeter : Meter row := pairMeter vertexMeter (listMeter routeMeter route_positive)
theorem row_positive : Positive row := pair_positive_left _ _ vertex_positive

/-- Measures certificate decoding by combining the graph meter with a list meter for rows. -/
def certificateMeter : Meter certificate := by
  unfold certificate
  refine recordMeter (pairMeter graphMeter (listMeter rowMeter row_positive)) _ _ _ ?_
  rintro ⟨d,rs⟩ c h
  cases h
  rfl

/-- Combines the decoding meters for the graph, production list and certificate fields of a package. -/
def packageMeter : Meter package := by
  unfold package
  refine recordMeter (pairMeter graphMeter (pairMeter productionListMeter certificateMeter)) _ _ _ ?_
  rintro ⟨d,xs,c⟩ p h
  cases h
  rfl

def decodeRun (bs : Bits) : Option DLDS.Package × Nat :=
  let p := packageMeter.run bs
  match p.1 with
  | none => (none,p.2+8)
  | some (x,rest) => (if rest.isEmpty then some x else none,p.2+8)

theorem decodeRun_result (bs : Bits) : (decodeRun bs).1 = package.decode bs := by
  simp only [decodeRun,DLDS.Encoding.BitCost.Codec.decode,← packageMeter.result bs]
  cases (packageMeter.run bs).1 <;> rfl

def decoderBudget (N : Nat) : Nat := packageMeter.budget N+8

theorem decodeRun_bound (bs : Bits) : (decodeRun bs).2 ≤ decoderBudget bs.length := by
  have := packageMeter.bound bs.length bs (Nat.le_refl _)
  cases e : (packageMeter.run bs).1 <;> simp only [decodeRun,e,decoderBudget] <;> omega

/-- The reverse input/data bridge, valid for noncanonical successful streams. -/
theorem decoded_size (bs : Bits) (p : DLDS.Package)
    (h : package.decode bs = some p) : DLDS.Encoding.BitCost.Cost.package p ≤ bs.length := by
  unfold DLDS.Encoding.BitCost.Codec.decode at h
  cases e : package.parse bs with
  | none => simp [e] at h
  | some q =>
    rcases q with ⟨x,rest⟩
    simp only [e,Option.bind_some] at h
    change (if rest.isEmpty then some x else none) = some p at h
    split at h
    · cases h
      have := packageMeter.span bs _ rest e
      rw [package_length] at this
      omega
    · contradiction

end DLDS.Encoding.BitCost.Decode
