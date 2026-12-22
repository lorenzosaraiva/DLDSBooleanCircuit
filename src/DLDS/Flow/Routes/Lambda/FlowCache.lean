import DLDS.Flow.Routes.Lambda.FlowModel
import DLDS.Flow.Routes.RouteFlow.Closure

 

open DLDS.Flow.Semantic DLDS.Flow.Routes

namespace DLDS.Flow.LambdaFlow

set_option maxHeartbeats 1000000
set_option maxRecDepth 100000


private theorem mixed_congr (d : Graph) (guard : Guard) (v : Vertex)
    (left right : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (agree : ∀ u ∈ predsOf d v, left u = right u) :
    mixedWith d guard v left = mixedWith d guard v right := by
  unfold mixedWith
  split
  · apply List.flatMap_congr
    intro u hu
    rw [agree u hu]
  · rfl

private theorem reseed_congr (d : Graph) (guard : Guard) (v : Vertex)
    (left right : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (agree : ∀ u ∈ predsOf d v, left u = right u) :
    reseedWith d guard v left = reseedWith d guard v right := by
  unfold reseedWith
  dsimp only
  split
  · rfl
  · apply congrArg List.eraseDups
    apply congrArg₂ (· ++ ·)
    · unfold elimReseedWith
      apply List.flatMap_congr
      intro pair hpair
      rcases pair with ⟨major, minor⟩
      obtain ⟨hmajor, hminor⟩ := mem_preds_of_mem_elimPairsAt hpair
      dsimp only
      rw [agree minor hminor, agree major hmajor]
    · unfold introReseedWith
      cases hp : predsOf d v with
      | nil => rfl
      | cons u rest =>
          cases rest with
          | nil =>
              have hu : u ∈ predsOf d v := by simp [hp]
              cases v.FORMULA <;> simp [agree u hu]
          | cons other rest => rfl

theorem stepWith_congr_of_preds (d : Graph) (ordinary reseed : Guard) (v : Vertex)
    (left right : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (agree : ∀ u ∈ predsOf d v, left u = right u) :
    stepWith d ordinary reseed left v = stepWith d ordinary reseed right v := by
  by_cases source : (v.HYPOTHESIS || (predsOf d v).isEmpty) = true
  · simp [stepWith, source]
  · simp only [stepWith, source, Bool.false_eq_true, if_false]
    apply congrArg List.eraseDups
    apply congrArg₂ (· ++ ·)
    · by_cases pairs : (elimPairsAt d v).isEmpty = true
      · simp only [pairs, if_true]
        cases hp : predsOf d v with
        | nil => rfl
        | cons u rest =>
            cases rest with
            | nil =>
                have hu : u ∈ predsOf d v := by simp [hp]
                cases v.FORMULA <;> simp [agree u hu]
            | cons other rest => rfl
      · simp only [pairs, Bool.false_eq_true, if_false]
        apply congrArg₂ (· ++ ·)
        · apply List.flatMap_congr
          intro pair hpair
          rcases pair with ⟨major, minor⟩
          obtain ⟨hmajor, hminor⟩ := mem_preds_of_mem_elimPairsAt hpair
          dsimp only
          rw [agree minor hminor, agree major hmajor]
        · exact mixed_congr d ordinary v left right agree
    · exact reseed_congr d reseed v left right agree


end DLDS.Flow.LambdaFlow
