import DLDS.Compression.Rules.MUE


namespace DLDS.Compression.RuleCatalogue

/-- Distinguishes fresh, extended, context and extended-context rule stages. -/
inductive Stage where | fresh | extended | context | extendedContext
  deriving DecidableEq, Repr
/-- Distinguishes a common consumer from distinct consumers. -/
inductive Consumer where | common | distinct
  deriving DecidableEq, Repr
structure Shape where
  stage : Stage
  consumer : Consumer
  left : DLDS.Compression.Contraction.Kind
  right : DLDS.Compression.Contraction.Kind
  deriving DecidableEq, Repr

/-- Enumerates the contraction schemas by the kinds of the centres, their consumers and whether a centre has already been merged. -/
inductive Rule where
  | freshDistinctHypothesisHypothesis
  | freshDistinctHypothesisIntroduction
  | freshDistinctHypothesisElimination
  | freshDistinctIntroductionHypothesis
  | freshDistinctIntroductionElimination
  | freshDistinctIntroductionIntroduction
  | freshDistinctEliminationHypothesis
  | freshDistinctEliminationIntroduction
  | freshDistinctEliminationElimination
  | extendedDistinctExtendedHypothesis
  | extendedDistinctExtendedElimination
  | extendedDistinctExtendedIntroduction
  | contextDistinctEliminationIntroduction
  | contextCommonEliminationIntroduction
  | contextDistinctEliminationElimination
  | contextCommonEliminationElimination
  | contextDistinctEliminationHypothesis
  | contextCommonEliminationHypothesis
  | contextDistinctIntroductionIntroduction
  | contextCommonIntroductionIntroduction
  | contextDistinctIntroductionElimination
  | contextCommonIntroductionElimination
  | contextDistinctIntroductionHypothesis
  | contextCommonIntroductionHypothesis
  | contextDistinctHypothesisIntroduction
  | contextCommonHypothesisIntroduction
  | contextDistinctHypothesisElimination
  | contextCommonHypothesisElimination
  | contextDistinctHypothesisHypothesis
  | contextCommonHypothesisHypothesis
  | extendedContextDistinctExtendedHypothesis
  | extendedContextCommonExtendedHypothesis
  | extendedContextDistinctExtendedElimination
  | extendedContextCommonExtendedElimination
  | extendedContextDistinctExtendedIntroduction
  | extendedContextCommonExtendedIntroduction
  | contextCommonExtendedHypothesis
  | contextDistinctExtendedHypothesis
  deriving DecidableEq, Repr

def Rule.shape : Rule → Shape
  | .freshDistinctHypothesisHypothesis => ⟨.fresh, .distinct, .hypothesis, .hypothesis⟩
  | .freshDistinctHypothesisIntroduction => ⟨.fresh, .distinct, .hypothesis, .introduction⟩
  | .freshDistinctHypothesisElimination => ⟨.fresh, .distinct, .hypothesis, .elimination⟩
  | .freshDistinctIntroductionHypothesis => ⟨.fresh, .distinct, .introduction, .hypothesis⟩
  | .freshDistinctIntroductionElimination => ⟨.fresh, .distinct, .introduction, .elimination⟩
  | .freshDistinctIntroductionIntroduction => ⟨.fresh, .distinct, .introduction, .introduction⟩
  | .freshDistinctEliminationHypothesis => ⟨.fresh, .distinct, .elimination, .hypothesis⟩
  | .freshDistinctEliminationIntroduction => ⟨.fresh, .distinct, .elimination, .introduction⟩
  | .freshDistinctEliminationElimination => ⟨.fresh, .distinct, .elimination, .elimination⟩
  | .extendedDistinctExtendedHypothesis => ⟨.extended, .distinct, .extended, .hypothesis⟩
  | .extendedDistinctExtendedElimination => ⟨.extended, .distinct, .extended, .elimination⟩
  | .extendedDistinctExtendedIntroduction => ⟨.extended, .distinct, .extended, .introduction⟩
  | .contextDistinctEliminationIntroduction => ⟨.context, .distinct, .elimination, .introduction⟩
  | .contextCommonEliminationIntroduction => ⟨.context, .common, .elimination, .introduction⟩
  | .contextDistinctEliminationElimination => ⟨.context, .distinct, .elimination, .elimination⟩
  | .contextCommonEliminationElimination => ⟨.context, .common, .elimination, .elimination⟩
  | .contextDistinctEliminationHypothesis => ⟨.context, .distinct, .elimination, .hypothesis⟩
  | .contextCommonEliminationHypothesis => ⟨.context, .common, .elimination, .hypothesis⟩
  | .contextDistinctIntroductionIntroduction => ⟨.context, .distinct, .introduction, .introduction⟩
  | .contextCommonIntroductionIntroduction => ⟨.context, .common, .introduction, .introduction⟩
  | .contextDistinctIntroductionElimination => ⟨.context, .distinct, .introduction, .elimination⟩
  | .contextCommonIntroductionElimination => ⟨.context, .common, .introduction, .elimination⟩
  | .contextDistinctIntroductionHypothesis => ⟨.context, .distinct, .introduction, .hypothesis⟩
  | .contextCommonIntroductionHypothesis => ⟨.context, .common, .introduction, .hypothesis⟩
  | .contextDistinctHypothesisIntroduction => ⟨.context, .distinct, .hypothesis, .introduction⟩
  | .contextCommonHypothesisIntroduction => ⟨.context, .common, .hypothesis, .introduction⟩
  | .contextDistinctHypothesisElimination => ⟨.context, .distinct, .hypothesis, .elimination⟩
  | .contextCommonHypothesisElimination => ⟨.context, .common, .hypothesis, .elimination⟩
  | .contextDistinctHypothesisHypothesis => ⟨.context, .distinct, .hypothesis, .hypothesis⟩
  | .contextCommonHypothesisHypothesis => ⟨.context, .common, .hypothesis, .hypothesis⟩
  | .extendedContextDistinctExtendedHypothesis => ⟨.extendedContext, .distinct, .extended, .hypothesis⟩
  | .extendedContextCommonExtendedHypothesis => ⟨.extendedContext, .common, .extended, .hypothesis⟩
  | .extendedContextDistinctExtendedElimination => ⟨.extendedContext, .distinct, .extended, .elimination⟩
  | .extendedContextCommonExtendedElimination => ⟨.extendedContext, .common, .extended, .elimination⟩
  | .extendedContextDistinctExtendedIntroduction => ⟨.extendedContext, .distinct, .extended, .introduction⟩
  | .extendedContextCommonExtendedIntroduction => ⟨.extendedContext, .common, .extended, .introduction⟩
  | .contextCommonExtendedHypothesis => ⟨.context, .common, .extended, .hypothesis⟩
  | .contextDistinctExtendedHypothesis => ⟨.context, .distinct, .extended, .hypothesis⟩


def Rule.name : Rule → String
  | .freshDistinctHypothesisHypothesis => "R0HH"
  | .freshDistinctHypothesisIntroduction => "R0HI"
  | .freshDistinctHypothesisElimination => "R0HE"
  | .freshDistinctIntroductionHypothesis => "R0IH"
  | .freshDistinctIntroductionElimination => "R0IE"
  | .freshDistinctIntroductionIntroduction => "R0II"
  | .freshDistinctEliminationHypothesis => "R0EH"
  | .freshDistinctEliminationIntroduction => "R0EI"
  | .freshDistinctEliminationElimination => "R0EE"
  | .extendedDistinctExtendedHypothesis => "R1XH"
  | .extendedDistinctExtendedElimination => "R1XE"
  | .extendedDistinctExtendedIntroduction => "R1XI"
  | .contextDistinctEliminationIntroduction => "Rv2EI"
  | .contextCommonEliminationIntroduction => "Re2EI"
  | .contextDistinctEliminationElimination => "Rv2EE"
  | .contextCommonEliminationElimination => "Re2EE"
  | .contextDistinctEliminationHypothesis => "Rv2EH"
  | .contextCommonEliminationHypothesis => "Re2EH"
  | .contextDistinctIntroductionIntroduction => "Rv2II"
  | .contextCommonIntroductionIntroduction => "Re2II"
  | .contextDistinctIntroductionElimination => "Rv2IE"
  | .contextCommonIntroductionElimination => "Re2IE"
  | .contextDistinctIntroductionHypothesis => "Rv2IH"
  | .contextCommonIntroductionHypothesis => "Re2IH"
  | .contextDistinctHypothesisIntroduction => "Rv2HI"
  | .contextCommonHypothesisIntroduction => "Re2HI"
  | .contextDistinctHypothesisElimination => "Rv2HE"
  | .contextCommonHypothesisElimination => "Re2HE"
  | .contextDistinctHypothesisHypothesis => "Rv2HH"
  | .contextCommonHypothesisHypothesis => "Re2HH"
  | .extendedContextDistinctExtendedHypothesis => "Rv3XH"
  | .extendedContextCommonExtendedHypothesis => "Re3XH"
  | .extendedContextDistinctExtendedElimination => "Rv3XE"
  | .extendedContextCommonExtendedElimination => "Re3XE"
  | .extendedContextDistinctExtendedIntroduction => "Rv3XI"
  | .extendedContextCommonExtendedIntroduction => "Re3XI"
  | .contextCommonExtendedHypothesis => "Re2XH"
  | .contextDistinctExtendedHypothesis => "Rv2XH"

/-- Lists the contraction schemas in catalogue order, beginning with the fresh distinct-consumer cases. -/
def Rule.all : List Rule := [
  .freshDistinctHypothesisHypothesis,
  .freshDistinctHypothesisIntroduction,
  .freshDistinctHypothesisElimination,
  .freshDistinctIntroductionHypothesis,
  .freshDistinctIntroductionElimination,
  .freshDistinctIntroductionIntroduction,
  .freshDistinctEliminationHypothesis,
  .freshDistinctEliminationIntroduction,
  .freshDistinctEliminationElimination,
  .extendedDistinctExtendedHypothesis,
  .extendedDistinctExtendedElimination,
  .extendedDistinctExtendedIntroduction,
  .contextDistinctEliminationIntroduction,
  .contextCommonEliminationIntroduction,
  .contextDistinctEliminationElimination,
  .contextCommonEliminationElimination,
  .contextDistinctEliminationHypothesis,
  .contextCommonEliminationHypothesis,
  .contextDistinctIntroductionIntroduction,
  .contextCommonIntroductionIntroduction,
  .contextDistinctIntroductionElimination,
  .contextCommonIntroductionElimination,
  .contextDistinctIntroductionHypothesis,
  .contextCommonIntroductionHypothesis,
  .contextDistinctHypothesisIntroduction,
  .contextCommonHypothesisIntroduction,
  .contextDistinctHypothesisElimination,
  .contextCommonHypothesisElimination,
  .contextDistinctHypothesisHypothesis,
  .contextCommonHypothesisHypothesis,
  .extendedContextDistinctExtendedHypothesis,
  .extendedContextCommonExtendedHypothesis,
  .extendedContextDistinctExtendedElimination,
  .extendedContextCommonExtendedElimination,
  .extendedContextDistinctExtendedIntroduction,
  .extendedContextCommonExtendedIntroduction,
  .contextCommonExtendedHypothesis,
  .contextDistinctExtendedHypothesis]

/-- The catalogue contains no repeated rule and lists the displayed rule names in the specified order. -/
theorem catalogue_names : Rule.all.Nodup ∧ Rule.all.map Rule.name = [
  "R0HH",
  "R0HI",
  "R0HE",
  "R0IH",
  "R0IE",
  "R0II",
  "R0EH",
  "R0EI",
  "R0EE",
  "R1XH",
  "R1XE",
  "R1XI",
  "Rv2EI",
  "Re2EI",
  "Rv2EE",
  "Re2EE",
  "Rv2EH",
  "Re2EH",
  "Rv2II",
  "Re2II",
  "Rv2IE",
  "Re2IE",
  "Rv2IH",
  "Re2IH",
  "Rv2HI",
  "Re2HI",
  "Rv2HE",
  "Re2HE",
  "Rv2HH",
  "Re2HH",
  "Rv3XH",
  "Re3XH",
  "Rv3XE",
  "Re3XE",
  "Rv3XI",
  "Re3XI",
  "Re2XH",
  "Rv2XH"] := by decide
/-- The list of rule shapes in the catalogue has no duplicates. -/
theorem unique_shapes : (Rule.all.map Rule.shape).Nodup := by decide


end DLDS.Compression.RuleCatalogue
