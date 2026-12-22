import DLDS.Size.Cost.CheckerLocalBounds
import DLDS.Size.Cost.CombinedRoutesProduction

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost DLDS.Size.VerifyCost DLDS.Size.CheckerCost
namespace DLDS.Flow.Costed

theorem words_length (e z : Bool) (tail : ColourPath) (ss : List (Seed Vertex)) :
    (DLDS.Compression.Output.words e z tail ss).length <= ss.length+1 := by
  simpa [DLDS.Flow.SeedFirstProduction.words,DLDS.Compression.Output.words] using
    (DLDS.Size.VerifyCost.words_length false z tail ss)

theorem words_payload (e z : Bool) (tail : ColourPath) (ss : List (Seed Vertex)) (K : Nat)
    (ht : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral tail <= K) (hs : forall s, Membership.mem ss s -> DLDS.Encoding.BitCost.Cost.seed s <= K)
    (w : ColourPath) (hw : Membership.mem (DLDS.Compression.Output.words e z tail ss) w) :
    DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral w <= K := by
  apply DLDS.Size.CheckerCost.words_payload false z tail ss K ht hs w
  simpa [DLDS.Flow.SeedFirstProduction.words,DLDS.Compression.Output.words] using hw

theorem production_length (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex)
    (p : DLDS.Flow.ProductionRows.Production) (R : Nat)
    (rows : ∀ u, (prior u).length ≤ R) :
    (DLDS.Compression.Output.production prior v p).length ≤ (R+1)^2*(p.seeds.length+1) := by
  cases p with
  | hyp ss =>
    simp only [DLDS.Compression.Output.production,List.length_map,Rule.seeds]
    calc
      ss.length ≤ 1*(ss.length+1) := by omega
      _ ≤ (R+1)^2*(ss.length+1) := Nat.mul_le_mul_right _ (by
        have hp : 0 < (R+1)^2 := by positivity
        omega)
  | intro a u ss =>
    refine (_root_.DLDS.Flow.ProductionRows.Export.flat_length_bound _ _ (ss.length+1) ?_).trans ?_
    · intro r hr
      cases h : cross u r with
      | none => simp
      | some tail => simpa only [List.length_map] using words_length r.2.isEmpty (u.colour == 0) tail ss
    · have := rows u.port
      simp only [Rule.seeds]
      exact Nat.mul_le_mul_right _ (by nlinarith)
  | elim ma mi ss =>
    refine (_root_.DLDS.Flow.ProductionRows.Export.flat_length_bound _ _ (R*(ss.length+1)) ?_).trans ?_
    · intro rm hm
      refine (_root_.DLDS.Flow.ProductionRows.Export.flat_length_bound _ _ (ss.length+1) ?_).trans ?_
      · intro rn hn
        cases h : cross ma rm <;> cases k : cross mi rn <;> simp only
        all_goals try simp
        split
        · simpa only [List.length_map] using words_length (rm.2.isEmpty && rn.2.isEmpty)
            (ma.colour == 0 && mi.colour == 0) _ ss
        · simp
      · exact Nat.mul_le_mul_right _ (rows mi.port)
    · have := rows ma.port
      simp only [Rule.seeds]
      calc
        (prior ma.port).length*(R*(ss.length+1)) ≤ R*(R*(ss.length+1)) := Nat.mul_le_mul_right _ this
        _ = R^2*(ss.length+1) := by ring
        _ ≤ (R+1)^2*(ss.length+1) := Nat.mul_le_mul_right _ (by nlinarith)
theorem production_payload (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex)
    (p : DLDS.Flow.ProductionRows.Production) (K : Nat) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K)
    (hp : DLDS.Encoding.BitCost.Cost.rule p ≤ K) (rows : ∀ u, ∀ r ∈ prior u, DLDS.Encoding.BitCost.Cost.route r ≤ K)
    (r : _root_.DLDS.Flow.Routes.Route) (hr : r ∈ DLDS.Compression.Output.production prior v p) :
    DLDS.Encoding.BitCost.Cost.route r ≤ 8*(K+1) := by
  have seeds : ∀ s ∈ p.seeds, DLDS.Encoding.BitCost.Cost.seed s ≤ K :=
    fun s hs => (rule_seed_size p s hs).trans hp
  cases p with
  | hyp ss =>
    obtain ⟨s,hs,rfl⟩ := List.mem_map.mp hr
    have sw := (seed_word_size s).trans (seeds s hs)
    have nf := normalize_size [v.FORMULA]
    have fs : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula [v.FORMULA] ≤ K+3 := by
      unfold DLDS.Encoding.BitCost.Cost.vertex at hv; simp [DLDS.Encoding.BitCost.Cost.list,DLDS.Encoding.BitCost.Cost.numeral]; omega
    simp only [DLDS.Encoding.BitCost.Cost.route]; omega
  | intro a u ss =>
    obtain ⟨input,hi,h⟩ := List.mem_flatMap.mp hr
    have pi := rows u.port input hi
    cases hc : cross u input with
    | none => simp [hc] at h
    | some tail =>
      simp only [hc,List.mem_map] at h
      obtain ⟨w,hw,rfl⟩ := h
      have cs := crossing_size u input tail hc
      have wt := words_payload _ _ tail ss K (by unfold DLDS.Encoding.BitCost.Cost.route at pi; omega) seeds w hw
      have ds := remove_size input.1 a
      simp only [DLDS.Encoding.BitCost.Cost.route] at *; omega
  | elim ma mi ss =>
    obtain ⟨rm,hm,h⟩ := List.mem_flatMap.mp hr
    obtain ⟨rn,hn,h⟩ := List.mem_flatMap.mp h
    have pm := rows ma.port rm hm
    have pn := rows mi.port rn hn
    cases hl : cross ma rm <;> cases hr' : cross mi rn <;> simp only [hl,hr'] at h
    all_goals try contradiction
    rename_i left right
    split at h
    · obtain ⟨w,hw,rfl⟩ := List.mem_map.mp h
      have cs := crossing_size ma rm left hl
      have wt := words_payload _ _ left ss K (by unfold DLDS.Encoding.BitCost.Cost.route at pm; omega) seeds w hw
      have ds := combinedRoutes_size rn.1 rm.1
      simp only [DLDS.Encoding.BitCost.Cost.route] at *; omega
    · contradiction

end DLDS.Flow.Costed
