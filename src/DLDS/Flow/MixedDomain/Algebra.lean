import DLDS.Flow.MixedDomain.DAG
import DLDS.Flow.MixedDomain.Local

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow
open DLDS.Flow.ProductionRows (ProductionEntries Production)
inductive Local (productionList : ProductionEntries) (d : Graph) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (v : Vertex) : _root_.DLDS.Flow.Routes.Route → Prop where
  | hyp (selected : Selected productionList d v (.hyp seeds)) (member : seed ∈ seeds) :
      Local productionList d prior v (_root_.DLDS.Flow.normalizeDep [v.FORMULA], seed.word)
  | intro (selected : Selected productionList d v (.intro a u seeds))
      (input : r ∈ prior u.port) (crossing : cross u r = some tail)
      (word : w ∈ DLDS.Flow.SeedFirstProduction.words r.2.isEmpty (u.colour == 0) tail seeds) :
      Local productionList d prior v (depRemove r.1 a,w)
  | elim (selected : Selected productionList d v (.elim major minor seeds))
      (left : rm ∈ prior major.port) (right : rn ∈ prior minor.port)
      (majorCross : cross major rm = some tail) (minorCross : cross minor rn = some tail)
      (word : w ∈ DLDS.Flow.SeedFirstProduction.words (rm.2.isEmpty && rn.2.isEmpty) (major.colour == 0 && minor.colour == 0) tail seeds) :
      Local productionList d prior v (mergeDependencies rn.1 rm.1,w)

theorem local_iff (productionList : ProductionEntries) (d : Graph) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) : r ∈ step productionList d prior v ↔ Local productionList d prior v r := by
  constructor
  · intro h
    simp only [step,DLDS.Flow.SeedFirstProduction.step,List.mem_eraseDups,List.mem_flatMap] at h
    obtain ⟨⟨place,p⟩,entry,h⟩ := h
    split at h
    · rename_i same
      have equal : place=v := by simpa using same
      subst place
      unfold DLDS.Flow.SeedFirstProduction.contribution at h
      split at h
      · rename_i permission
        have selected : Selected productionList d v p := ⟨entry,permission⟩
        cases p with
        | hyp seeds =>
          obtain ⟨seed,hs,rfl⟩ := List.mem_map.mp h
          exact .hyp selected hs
        | intro a u seeds =>
          simp only [production,DLDS.Flow.SeedFirstProduction.production] at h
          obtain ⟨input,hi,h⟩ := List.mem_flatMap.mp h
          cases hc : cross u input with
          | none => simp [production,DLDS.Flow.SeedFirstProduction.production,hc] at h
          | some tail =>
            simp only [hc] at h
            obtain ⟨word,hw,rfl⟩ := List.mem_map.mp h
            exact .intro selected hi hc hw
        | elim major minor seeds =>
          simp only [production,DLDS.Flow.SeedFirstProduction.production] at h
          obtain ⟨rm,hm,h⟩ := List.mem_flatMap.mp h
          obtain ⟨rn,hn,h⟩ := List.mem_flatMap.mp h
          cases hl : cross major rm <;> cases hr : cross minor rn <;>
            simp only [hl,hr] at h
          all_goals try contradiction
          split at h
          · rename_i same
            have eq := beq_iff_eq.mp same
            cases eq
            obtain ⟨word,hw,rfl⟩ := List.mem_map.mp h
            exact .elim selected hm hn hl hr hw
          · contradiction
      · contradiction
    · contradiction
  · intro h
    have insert (p : Production) (s : Selected productionList d v p)
        (member : r ∈ production prior v p) : r ∈ step productionList d prior v := by
      simp only [step,DLDS.Flow.SeedFirstProduction.step,List.mem_eraseDups,List.mem_flatMap]
      exact ⟨(v,p),s.1,by simpa [DLDS.Flow.SeedFirstProduction.contribution,s.2] using member⟩
    cases h with
    | hyp selected member => exact insert _ selected (List.mem_map.mpr ⟨_,member,rfl⟩)
    | intro selected input crossing word =>
      apply insert _ selected
      simp only [production,DLDS.Flow.SeedFirstProduction.production]
      exact List.mem_flatMap.mpr ⟨_,input,by
        simp only [crossing]
        exact List.mem_map.mpr ⟨_,word,rfl⟩⟩
    | elim selected left right majorCross minorCross word =>
      apply insert _ selected
      simp only [production,DLDS.Flow.SeedFirstProduction.production]
      exact List.mem_flatMap.mpr ⟨_,left,List.mem_flatMap.mpr ⟨_,right,by
        simp only [majorCross,minorCross,beq_self_eq_true,if_true]
        exact List.mem_map.mpr ⟨_,word,rfl⟩⟩⟩

end DLDS.Flow

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.Readings
open DLDS.Flow.ProductionRows (ProductionEntries)


theorem evaluate_mono (productionList : ProductionEntries) (d : Graph) (n m : Nat) (le : n≤m) (v) :
    _root_.DLDS.Flow.evaluateSeedFirst productionList d n v ⊆ _root_.DLDS.Flow.evaluateSeedFirst productionList d m v := by
  induction n generalizing m v with
  | zero => intro r h; cases h
  | succ n ih =>
    cases m with
    | zero => omega
    | succ m => exact prior_mono productionList d _ _ (fun u => ih m (by omega) u) v


theorem standard (productionList : ProductionEntries) (d : Graph) (domain : _root_.DLDS.Flow.WellFormed d) (v : Vertex) (listed : v∈d.NODES)
    (n : Nat) (enough : stdFuel d ≤ n) : _root_.DLDS.Flow.evaluateSeedFirst productionList d n v = _root_.DLDS.Flow.evaluateSeedFirst productionList d (stdFuel d) v := by
  obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le enough
  induction k with
  | zero => simp
  | succ k ih =>
    have h := kernel_succ_stable (kernel productionList) d domain v listed (stdFuel d+k)
      (by have bound := countAbove_le d v; unfold stdFuel; omega)
    have same : _root_.DLDS.Flow.evaluateSeedFirst productionList d (stdFuel d+(k+1)) v = _root_.DLDS.Flow.evaluateSeedFirst productionList d (stdFuel d+k) v := by
      simpa only [Nat.add_assoc] using h
    exact same.trans (ih (by omega))


end DLDS.Flow.Readings

end
