import DLDS.Flow.Routes.ProductionRows
import DLDS.Size.Bits.ResidualWords

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Certificate.Local
namespace DLDS.Flow.ProductionRows

def Selected (productionList : ProductionEntries) (d : Graph) (v : Vertex) (p : Production) : Prop :=
  (v,p) ∈ productionList ∧ authorizedB d v p = true

inductive Local (productionList : ProductionEntries) (d : Graph) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (v : Vertex) : _root_.DLDS.Flow.Routes.Route → Prop where
  | hyp (selected : Selected productionList d v (.hyp seeds)) (member : seed ∈ seeds) :
      Local productionList d prior v (_root_.DLDS.Flow.normalizeDep [v.FORMULA], seed.word)
  | intro (selected : Selected productionList d v (.intro a u seeds))
      (input : r ∈ prior u.port) (crossing : cross u r = some tail)
      (word : w ∈ continuations (u.colour == 0) tail seeds) :
      Local productionList d prior v (depRemove r.1 a,w)
  | elim (selected : Selected productionList d v (.elim major minor seeds))
      (left : rm ∈ prior major.port) (right : rn ∈ prior minor.port)
      (majorCross : cross major rm = some tail) (minorCross : cross minor rn = some tail)
      (word : w ∈ continuations (major.colour == 0 && minor.colour == 0) tail seeds) :
      Local productionList d prior v (mergeDependencies rn.1 rm.1,w)

theorem mem_step_iff (productionList : ProductionEntries) (d : Graph) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) : r ∈ step productionList d prior v ↔ Local productionList d prior v r := by
  constructor
  · intro h
    simp only [step,List.mem_eraseDups,List.mem_flatMap] at h
    obtain ⟨⟨place,p⟩,entry,h⟩ := h
    split at h
    · rename_i same
      have equal : place=v := by simpa using same
      subst place
      unfold contribution at h
      split at h
      · rename_i permission
        have selected : Selected productionList d v p := ⟨entry,permission⟩
        cases p with
        | hyp seeds =>
          obtain ⟨seed,hs,rfl⟩ := List.mem_map.mp h
          exact .hyp selected hs
        | intro a u seeds =>
          simp only [spec,DLDS.Flow.ProductionFlow.step] at h
          obtain ⟨input,hi,h⟩ := List.mem_flatMap.mp h
          cases hc : cross u input with
          | none => simp [spec,DLDS.Flow.ProductionFlow.step,hc] at h
          | some tail =>
            simp only [hc] at h
            obtain ⟨word,hw,rfl⟩ := List.mem_map.mp h
            exact .intro selected hi hc hw
        | elim major minor seeds =>
          simp only [spec,DLDS.Flow.ProductionFlow.step] at h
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
        (member : r ∈ DLDS.Flow.ProductionFlow.step (spec p) prior v) : r ∈ step productionList d prior v := by
      simp only [step,List.mem_eraseDups,List.mem_flatMap]
      exact ⟨(v,p),s.1,by simpa [contribution,s.2] using member⟩
    cases h with
    | hyp selected member => exact insert _ selected (List.mem_map.mpr ⟨_,member,rfl⟩)
    | intro selected input crossing word =>
      apply insert _ selected
      simp only [spec,DLDS.Flow.ProductionFlow.step]
      exact List.mem_flatMap.mpr ⟨_,input,by
        simp only [crossing]
        exact List.mem_map.mpr ⟨_,word,rfl⟩⟩
    | elim selected left right majorCross minorCross word =>
      apply insert _ selected
      simp only [spec,DLDS.Flow.ProductionFlow.step]
      exact List.mem_flatMap.mpr ⟨_,left,List.mem_flatMap.mpr ⟨_,right,by
        simp only [majorCross,minorCross,beq_self_eq_true,if_true]
        exact List.mem_map.mpr ⟨_,word,rfl⟩⟩⟩

theorem selected_pred (s : Selected productionList d v p) (h : u ∈ p.inputs) : u.port ∈ predsOf d v := by
  have checks := s.2
  simp only [authorizedB,Bool.and_eq_true] at checks
  exact DLDS.Flow.OnGraph.incoming_start_pred d v (u.edge id v)
    (of_decide_eq_true (List.all_eq_true.mp checks.1.2 u h))

theorem selected_seed (s : Selected productionList d v p) (h : seed ∈ p.seeds) :
    DLDS.Flow.FlowSize.ResidualAllowed d seed.word := by
  have checks := s.2
  simp only [authorizedB,Bool.and_eq_true] at checks
  have bound := List.all_eq_true.mp checks.2 seed h
  cases seed with
  | plain => exact Or.inl rfl
  | addressed start word =>
    exact DLDS.Flow.FlowSize.ancestral_allowed d (path start v word)
      (by simpa [seedBoundB] using bound)

theorem step_mono (productionList : ProductionEntries) (d : Graph) (a b : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (sub : ∀ u, a u ⊆ b u) (v : Vertex) : step productionList d a v ⊆ step productionList d b v := by
  intro r h
  apply (mem_step_iff _ _ _ _ _).mpr
  cases (mem_step_iff _ _ _ _ _).mp h with
  | hyp s member => exact .hyp s member
  | intro s input c w => exact .intro s (sub _ input) c w
  | elim s hm hn cm cn w => exact .elim s (sub _ hm) (sub _ hn) cm cn w

end DLDS.Flow.ProductionRows
