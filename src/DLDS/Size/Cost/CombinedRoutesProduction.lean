import DLDS.Compression.Driver.CombinedRoutesKernel
import DLDS.Size.Cost.CheckerProduction
import DLDS.Size.Cost.ProductionListBounds

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost DLDS.Size.VerifyCost
namespace DLDS.Flow.Costed
open DLDS.Size.CheckerCost

def wordsRun (priority originalEmpty zeroInputs : Bool) (tail : ColourPath)
    (seeds : List (Seed Vertex)) : List ColourPath × Nat :=
  DLDS.Size.CheckerCost.wordsRun (priority && originalEmpty) zeroInputs tail seeds

theorem words_result (priority e z : Bool) (w : ColourPath) (ss : List (Seed Vertex)) :
    (wordsRun priority e z w ss).1 = DLDS.Flow.SeedFirstProduction.words (priority && e) z w ss :=
  DLDS.Size.CheckerCost.words_result _ _ _ _

theorem words_bound (priority e z : Bool) (w : ColourPath) (ss : List (Seed Vertex)) :
    (wordsRun priority e z w ss).2 ≤ 64*(ss.length+1) :=
  DLDS.Size.CheckerCost.words_bound _ _ _ _

def introTrial (priority : Bool) (a : Formula) (u : Use Vertex) (ss : List (Seed Vertex)) (r : _root_.DLDS.Flow.Routes.Route) :
    List _root_.DLDS.Flow.Routes.Route × Nat :=
  let c := crossRun u r
  match c.1 with
  | none => ([],8+c.2)
  | some tail =>
    let z := natRun u.colour 0
    let w := wordsRun priority r.2.isEmpty z.1 tail ss
    let d := removeRun r.1 a
    let m := mapRun (fun word => ((d.1,word),8)) w.1
    (m.1,8+c.2+z.2+w.2+d.2+m.2)

def elimTrial (priority : Bool) (ma mi : Use Vertex) (ss : List (Seed Vertex)) (rm rn : _root_.DLDS.Flow.Routes.Route) :
    List _root_.DLDS.Flow.Routes.Route × Nat :=
  let l := crossRun ma rm
  let r := crossRun mi rn
  match l.1,r.1 with
  | some left,some right =>
    let eq := naturalsRun left right
    if eq.1 then
      let zm := natRun ma.colour 0
      let zn := natRun mi.colour 0
      let w := wordsRun priority (rm.2.isEmpty && rn.2.isEmpty) (zm.1 && zn.1) left ss
      let d := combinedRoutesRun rn.1 rm.1
      let m := mapRun (fun word => ((d.1,word),8)) w.1
      (m.1,16+l.2+r.2+eq.2+zm.2+zn.2+w.2+d.2+m.2)
    else ([],16+l.2+r.2+eq.2)
  | _,_ => ([],8+l.2+r.2)

theorem introTrial_result (priority : Bool) (a : Formula) (u : Use Vertex) (ss : List (Seed Vertex)) (r : _root_.DLDS.Flow.Routes.Route) :
    (DLDS.Flow.Costed.introTrial priority a u ss r).1 =
      match cross u r with
      | none => []
      | some tail => (DLDS.Flow.SeedFirstProduction.words (priority && r.2.isEmpty) (u.colour==0) tail ss).map
        (fun word => (depRemove r.1 a,word)) := by
  simp only [DLDS.Flow.Costed.introTrial,cross_result]
  split <;> simp [map_result,remove_result,words_result,natRun]

theorem elimTrial_result (priority : Bool) (ma mi : Use Vertex) (ss : List (Seed Vertex)) (rm rn : _root_.DLDS.Flow.Routes.Route) :
    (DLDS.Flow.Costed.elimTrial priority ma mi ss rm rn).1 =
      match cross ma rm,cross mi rn with
      | some left,some right => if left==right then
        (DLDS.Flow.SeedFirstProduction.words (priority && (rm.2.isEmpty && rn.2.isEmpty))
          (ma.colour==0 && mi.colour==0) left ss).map (fun word => (mergeDependencies rn.1 rm.1,word))
        else []
      | _,_ => [] := by
  simp only [DLDS.Flow.Costed.elimTrial,cross_result]
  split <;> simp [naturals_result,map_result,combinedRoutes_result,words_result,natRun]
  split <;> rfl

/-- Computes `m` as `mapRun (fun s : Seed Vertex => ((n.1,s.word),8)) ss`. The result is `(m.1,8+p.2+m.2)`. -/
def productionRun (priority : Bool) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route × Nat) (v : Vertex) :
    DLDS.Flow.ProductionRows.Production → List _root_.DLDS.Flow.Routes.Route × Nat
  | .hyp ss =>
    let n := normalizeRun [v.FORMULA]
    let m := mapRun (fun s : Seed Vertex => ((n.1,s.word),8)) ss
    (m.1,8+n.2+m.2)
  | .intro a u ss =>
    let p := prior u.port
    let m := flatMapRun (DLDS.Flow.Costed.introTrial priority a u ss) p.1
    (m.1,8+p.2+m.2)
  | .elim ma mi ss =>
    let p := prior ma.port
    let m := flatMapRun (fun rm =>
      let q := prior mi.port
      let n := flatMapRun (DLDS.Flow.Costed.elimTrial priority ma mi ss rm) q.1
      (n.1,8+q.2+n.2)) p.1
    (m.1,8+p.2+m.2)

theorem production_result (priority : Bool) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route × Nat) (v : Vertex) (p : DLDS.Flow.ProductionRows.Production) :
    (productionRun priority prior v p).1 = (if priority then DLDS.Flow.SeedFirstProduction.production else DLDS.Compression.Output.production)
      (fun x => (prior x).1) v p := by
  cases priority <;> cases p <;> simp [productionRun,DLDS.Flow.SeedFirstProduction.production,DLDS.Compression.Output.production,DLDS.Compression.Output.words,
    DLDS.Flow.SeedFirstProduction.words,continuations,map_result,flatMap_result,
    normalize_result,DLDS.Flow.Costed.introTrial_result,DLDS.Flow.Costed.elimTrial_result]
  all_goals rfl

theorem introTrial_length (priority : Bool) (a : Formula) (u : Use Vertex) (ss : List (Seed Vertex)) (r : _root_.DLDS.Flow.Routes.Route) :
    (DLDS.Flow.Costed.introTrial priority a u ss r).1.length ≤ ss.length+1 := by
  rw [DLDS.Flow.Costed.introTrial_result]; split
  · simp
  · simpa only [List.length_map] using DLDS.Size.VerifyCost.words_length _ _ _ _

theorem elimTrial_length (priority : Bool) (ma mi : Use Vertex) (ss : List (Seed Vertex)) (rm rn : _root_.DLDS.Flow.Routes.Route) :
    (DLDS.Flow.Costed.elimTrial priority ma mi ss rm rn).1.length ≤ ss.length+1 := by
  rw [DLDS.Flow.Costed.elimTrial_result]; split
  · split
    · simpa only [List.length_map] using DLDS.Size.VerifyCost.words_length _ _ _ _
    · simp
  · simp

theorem introTrial_bound (priority : Bool) (a : Formula) (u : Use Vertex) (ss : List (Seed Vertex))
    (r : _root_.DLDS.Flow.Routes.Route) (K : Nat) (ha : DLDS.Encoding.BitCost.Cost.formula a ≤ K) (hu : DLDS.Encoding.BitCost.Cost.use u ≤ K)
    (hr : DLDS.Encoding.BitCost.Cost.route r ≤ K) (hs : ss.length ≤ K) :
    (DLDS.Flow.Costed.introTrial priority a u ss r).2 ≤ trialBudget K := by
  have cc := cross_bound u r K hu hr
  have dd := remove_bound r.1 a K (by unfold DLDS.Encoding.BitCost.Cost.route at hr; omega) ha
  have dn := normalBudget_mono (show K ≤ 6*K+3 by omega)
  have zc : (natRun u.colour 0).2 ≤ 16*(K+1) := by
    dsimp [natRun]; unfold DLDS.Encoding.BitCost.Cost.use DLDS.Encoding.BitCost.Cost.numeral at hu; simp; omega
  dsimp only [DLDS.Flow.Costed.introTrial]
  split
  · dsimp only; unfold trialBudget; omega
  · rename_i tail he
    have wb := words_bound priority r.2.isEmpty (natRun u.colour 0).1 tail ss
    have wl : (wordsRun priority r.2.isEmpty (natRun u.colour 0).1 tail ss).1.length ≤ K+1 := by
      rw [words_result]; exact (DLDS.Size.VerifyCost.words_length _ _ _ _).trans (by omega)
    have mb := map_bound (fun word => (((removeRun r.1 a).1,word),8))
      (wordsRun priority r.2.isEmpty (natRun u.colour 0).1 tail ss).1 8 (by simp)
    dsimp only at *
    unfold trialBudget
    omega

theorem elimTrial_bound (priority : Bool) (ma mi : Use Vertex) (ss : List (Seed Vertex)) (rm rn : _root_.DLDS.Flow.Routes.Route)
    (K : Nat) (hm : DLDS.Encoding.BitCost.Cost.use ma ≤ K) (hn : DLDS.Encoding.BitCost.Cost.use mi ≤ K)
    (hrm : DLDS.Encoding.BitCost.Cost.route rm ≤ K) (hrn : DLDS.Encoding.BitCost.Cost.route rn ≤ K) (hs : ss.length ≤ K) :
    (DLDS.Flow.Costed.elimTrial priority ma mi ss rm rn).2 ≤ trialBudget K := by
  have lc := cross_bound ma rm K hm hrm
  have rc := cross_bound mi rn K hn hrn
  have dc := combinedRoutes_bound rn.1 rm.1 K (by unfold DLDS.Encoding.BitCost.Cost.route at hrn; omega)
    (by unfold DLDS.Encoding.BitCost.Cost.route at hrm; omega)
  have dn := normalBudget_mono (show 6*K+1 ≤ 6*K+3 by omega)
  have zm : (natRun ma.colour 0).2 ≤ 16*(K+1) := by
    dsimp [natRun]; unfold DLDS.Encoding.BitCost.Cost.use DLDS.Encoding.BitCost.Cost.numeral at hm; simp; omega
  have zn : (natRun mi.colour 0).2 ≤ 16*(K+1) := by
    dsimp [natRun]; unfold DLDS.Encoding.BitCost.Cost.use DLDS.Encoding.BitCost.Cost.numeral at hn; simp; omega
  dsimp only [DLDS.Flow.Costed.elimTrial]
  split
  · rename_i left right hl hr
    have cl : cross ma rm = some left := by simpa only [cross_result] using hl
    have cr : cross mi rn = some right := by simpa only [cross_result] using hr
    have sl := crossing_size ma rm left cl
    have sr := crossing_size mi rn right cr
    have ec : (naturalsRun left right).2 ≤ 16*(1+2*K) := by
      have e := naturals_bound left right
      unfold DLDS.Encoding.BitCost.Cost.route DLDS.Encoding.BitCost.Cost.list at hrm hrn sl sr
      omega
    split
    · have wb := words_bound priority (rm.2.isEmpty && rn.2.isEmpty)
        ((natRun ma.colour 0).1 && (natRun mi.colour 0).1) left ss
      have wl : (wordsRun priority (rm.2.isEmpty && rn.2.isEmpty)
          ((natRun ma.colour 0).1 && (natRun mi.colour 0).1) left ss).1.length ≤ K+1 := by
        rw [words_result]; exact (DLDS.Size.VerifyCost.words_length _ _ _ _).trans (by omega)
      have mb := map_bound (fun word => (((combinedRoutesRun rn.1 rm.1).1,word),8))
        (wordsRun priority (rm.2.isEmpty && rn.2.isEmpty)
          ((natRun ma.colour 0).1 && (natRun mi.colour 0).1) left ss).1 8 (by simp)
      dsimp only at *; unfold trialBudget; omega
    · dsimp only; unfold trialBudget; omega
  · dsimp only; unfold trialBudget; omega

theorem production_bound (priority : Bool) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route × Nat) (v : Vertex)
    (p : DLDS.Flow.ProductionRows.Production) (K L : Nat)
    (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) (hp : DLDS.Encoding.BitCost.Cost.rule p ≤ K)
    (lookups : ∀ u ∈ p.inputs, (prior u.port).2 ≤ L)
    (lengths : ∀ u ∈ p.inputs, (prior u.port).1.length ≤ K)
    (payloads : ∀ u ∈ p.inputs, ∀ r ∈ (prior u.port).1, DLDS.Encoding.BitCost.Cost.route r ≤ K) :
    (productionRun priority prior v p).2 ≤ productionBudget K L := by
  have hs := (DLDS.Size.VerifyCost.rule_seeds p).trans hp
  cases p with
  | hyp ss =>
    have fs : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula [v.FORMULA] ≤ 6*K+3 := by
      unfold DLDS.Encoding.BitCost.Cost.vertex at hv
      simp [DLDS.Encoding.BitCost.Cost.list,DLDS.Encoding.BitCost.Cost.numeral]; omega
    have nc := normalize_bound [v.FORMULA] (6*K+3) fs
    have mc := map_bound (fun s : Seed Vertex => (((normalizeRun [v.FORMULA]).1,s.word),8)) ss 8 (by simp)
    dsimp only [Rule.seeds] at hs
    dsimp only [productionRun]
    unfold productionBudget
    omega
  | intro a u ss =>
    have hu : DLDS.Encoding.BitCost.Cost.use u ≤ K := by simp only [DLDS.Encoding.BitCost.Cost.rule] at hp; omega
    have ha : DLDS.Encoding.BitCost.Cost.formula a ≤ K := by simp only [DLDS.Encoding.BitCost.Cost.rule] at hp; omega
    have lu := lookups u (by simp [Rule.inputs])
    have nu := lengths u (by simp [Rule.inputs])
    have rs := payloads u (by simp [Rule.inputs])
    dsimp only [Rule.seeds] at hs
    have fc := flatMap_bound (DLDS.Flow.Costed.introTrial priority a u ss) (prior u.port).1 (trialBudget K) (K+1)
      (fun r hr => DLDS.Flow.Costed.introTrial_bound priority a u ss r K ha hu (rs r hr) hs)
      (fun r _ => (DLDS.Flow.Costed.introTrial_length priority a u ss r).trans (by omega))
    have fc' : (flatMapRun (DLDS.Flow.Costed.introTrial priority a u ss) (prior u.port).1).2 ≤
        K*(trialBudget K+8*(K+1)+8)+8 := fc.trans (by gcongr)
    dsimp only [productionRun]
    unfold productionBudget
    omega
  | elim ma mi ss =>
    have hm : DLDS.Encoding.BitCost.Cost.use ma ≤ K := by simp only [DLDS.Encoding.BitCost.Cost.rule] at hp; omega
    have hn : DLDS.Encoding.BitCost.Cost.use mi ≤ K := by simp only [DLDS.Encoding.BitCost.Cost.rule] at hp; omega
    have lm := lookups ma (by simp [Rule.inputs])
    have ln := lookups mi (by simp [Rule.inputs])
    have nm := lengths ma (by simp [Rule.inputs])
    have nn := lengths mi (by simp [Rule.inputs])
    have pm := payloads ma (by simp [Rule.inputs])
    have pn := payloads mi (by simp [Rule.inputs])
    dsimp only [Rule.seeds] at hs
    have inner (rm : _root_.DLDS.Flow.Routes.Route) (hr : rm ∈ (prior ma.port).1) :
        (flatMapRun (DLDS.Flow.Costed.elimTrial priority ma mi ss rm) (prior mi.port).1).2 ≤
          K*(trialBudget K+8*(K+1)+8)+8 := by
      apply (flatMap_bound _ _ (trialBudget K) (K+1)
        (fun rn hrn => DLDS.Flow.Costed.elimTrial_bound priority ma mi ss rm rn K hm hn (pm rm hr) (pn rn hrn) hs)
        (fun rn _ => (DLDS.Flow.Costed.elimTrial_length priority ma mi ss rm rn).trans (by omega))).trans
      gcongr
    have lens (rm : _root_.DLDS.Flow.Routes.Route) :
        (flatMapRun (DLDS.Flow.Costed.elimTrial priority ma mi ss rm) (prior mi.port).1).1.length ≤ K*(K+1) := by
      rw [flatMap_result]
      apply (_root_.DLDS.Flow.ProductionRows.Export.flat_length_bound _ _ (K+1)
        (fun rn _ => (DLDS.Flow.Costed.elimTrial_length priority ma mi ss rm rn).trans (by omega))).trans
      gcongr
    have outer := flatMap_bound (fun rm =>
        let q := prior mi.port
        let n := flatMapRun (DLDS.Flow.Costed.elimTrial priority ma mi ss rm) q.1
        (n.1,8+q.2+n.2)) (prior ma.port).1
      (16+L+K*(trialBudget K+8*(K+1)+8)) (K*(K+1))
      (by intro rm hr; dsimp only; have := inner rm hr; omega)
      (by intro rm _; exact lens rm)
    have outer' := outer.trans (Nat.add_le_add_right
      (Nat.mul_le_mul_right _ nm) 8)
    dsimp only [productionRun] at outer' ⊢
    unfold productionBudget
    omega


end DLDS.Flow.Costed
