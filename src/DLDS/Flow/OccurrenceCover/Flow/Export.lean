import DLDS.Flow.OccurrenceCover.Flow.Tree

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.ProductionRows.Export
set_option maxHeartbeats 4000000

def withSeeds : Production → List (Seed Vertex) → Production
  | .hyp _, seeds => .hyp seeds
  | .intro a u _, seeds => .intro a u seeds
  | .elim m n _, seeds => .elim m n seeds

def atoms (p : Production) : List Production :=
  (match p with | .hyp _ => [] | _ => [withSeeds p []]) ++
    p.seeds.map (fun seed => withSeeds p [seed])

def splitProductions (d : Graph) (productionList : ProductionEntries) : ProductionEntries :=
  productionList.flatMap fun (v,p) =>
    if authorizedB d v p then (atoms p).map (v, ·) else []

theorem atom_authorized (d : Graph) (v : Vertex) (p q : Production)
    (h : authorizedB d v p = true) (hq : q ∈ atoms p) :
    authorizedB d v q = true := by
  cases p with
  | hyp seeds =>
    obtain ⟨seed, hs, rfl⟩ : ∃ seed ∈ seeds, Rule.hyp [seed] = q := by
      simpa [atoms, withSeeds, Rule.seeds] using hq
    simp_all [authorizedB, typedB, Rule.inputs, Rule.seeds, List.all_eq_true]
  | intro a u seeds =>
    have casesQ : q = .intro a u [] ∨ ∃ seed ∈ seeds, Rule.intro a u [seed] = q := by
      simpa [atoms, withSeeds, Rule.seeds] using hq
    rcases casesQ with rfl | ⟨seed, hs, rfl⟩ <;>
      simp_all [authorizedB, typedB, Rule.inputs, Rule.seeds, List.all_eq_true]
  | elim m n seeds =>
    have casesQ : q = .elim m n [] ∨ ∃ seed ∈ seeds, Rule.elim m n [seed] = q := by
      simpa [atoms, withSeeds, Rule.seeds] using hq
    rcases casesQ with rfl | ⟨seed, hs, rfl⟩ <;>
      simp_all [authorizedB, typedB, Rule.inputs, Rule.seeds, List.all_eq_true]

theorem continuations_mono (b : Bool) (tail : ColourPath) (a c : List (Seed Vertex))
    (sub : a ⊆ c) (f : ColourPath → _root_.DLDS.Flow.Routes.Route) :
    (continuations b tail a).map f ⊆ (continuations b tail c).map f := by
  intro x hx
  obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx
  apply List.mem_map.mpr
  refine ⟨w, ?_, rfl⟩
  unfold continuations at *
  simp only [List.mem_cons] at *
  rcases hw with h | h
  · exact Or.inl h
  · apply Or.inr
    split at h
    · rename_i yes
      rw [if_pos yes]
      obtain ⟨seed, hs, rfl⟩ := List.mem_map.mp h
      exact List.mem_map.mpr ⟨seed, sub hs, rfl⟩
    · contradiction

theorem atom_step (p : Production) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex)
    (r : _root_.DLDS.Flow.Routes.Route) :
    r ∈ DLDS.Flow.ProductionFlow.step (spec p) prior v ↔
      ∃ q ∈ atoms p, r ∈ DLDS.Flow.ProductionFlow.step (spec q) prior v := by
  cases p with
  | hyp seeds =>
      simp only [atoms, withSeeds, spec, DLDS.Flow.ProductionFlow.step, Rule.seeds, List.nil_append,
        List.mem_map, List.mem_cons, List.not_mem_nil, or_false]
      constructor <;> aesop
  | intro a u seeds =>
      simp only [atoms, withSeeds, Rule.seeds, List.mem_append, List.mem_singleton, List.mem_map, spec, DLDS.Flow.ProductionFlow.step]
      simp only [List.mem_flatMap]
      constructor
      · rintro ⟨input, hi, hr⟩
        cases hc : cross u input with
        | none => simp [hc] at hr
        | some tail =>
          simp only [hc, continuations, List.mem_map, List.mem_cons] at hr
          obtain ⟨word, hw, rfl⟩ := hr
          rcases hw with h | h
          · subst word; exact ⟨.intro a u [], Or.inl rfl,
              List.mem_flatMap.mpr ⟨input, hi, by simp [hc, continuations]⟩⟩
          · split at h
            · obtain ⟨seed, hs, rfl⟩ := List.mem_map.mp h
              exact ⟨.intro a u [seed], Or.inr ⟨seed, hs, rfl⟩,
                List.mem_flatMap.mpr ⟨input, hi, by simp_all [continuations]⟩⟩
            · contradiction
      · rintro ⟨q, hq, hr⟩
        rcases hq with rfl | ⟨seed, hs, rfl⟩
        all_goals
          obtain ⟨input, hi, hr⟩ := List.mem_flatMap.mp hr
          refine ⟨input, hi, ?_⟩
          cases hc : cross u input <;> simp only [hc] at hr ⊢
          · contradiction
          · apply continuations_mono _ _ _ seeds _ _ hr
            first | exact List.nil_subset _ | simpa using hs
  | elim major minor seeds =>
      simp only [atoms, withSeeds, Rule.seeds, List.mem_append, List.mem_singleton, List.mem_map, spec, DLDS.Flow.ProductionFlow.step]
      simp only [List.mem_flatMap]
      constructor
      · rintro ⟨rm, hm, rn, hn, hr⟩
        cases hc : cross major rm <;> cases hd : cross minor rn <;> simp only [hc, hd] at hr
        all_goals try contradiction
        split at hr
        · rename_i equal
          simp only [continuations, List.mem_map, List.mem_cons] at hr
          obtain ⟨word, hw, rfl⟩ := hr
          rcases hw with h | h
          · subst word
            exact ⟨.elim major minor [], Or.inl rfl,
              List.mem_flatMap.mpr ⟨rm, hm, List.mem_flatMap.mpr
                ⟨rn, hn, by simp [hc, hd, equal, continuations]⟩⟩⟩
          · split at h
            · obtain ⟨seed, hs, rfl⟩ := List.mem_map.mp h
              exact ⟨.elim major minor [seed], Or.inr ⟨seed, hs, rfl⟩,
                List.mem_flatMap.mpr ⟨rm, hm, List.mem_flatMap.mpr
                  ⟨rn, hn, by simp_all [continuations]⟩⟩⟩
            · contradiction
        · contradiction
      · rintro ⟨q, hq, hr⟩
        rcases hq with rfl | ⟨seed, hs, rfl⟩
        all_goals
          obtain ⟨rm, hm, rest⟩ := List.mem_flatMap.mp hr
          obtain ⟨rn, hn, hr⟩ := List.mem_flatMap.mp rest
          refine ⟨rm, hm, rn, hn, ?_⟩
          cases hc : cross major rm <;> cases hd : cross minor rn <;> simp only [hc, hd] at hr ⊢
          all_goals try contradiction
          split at hr
          · rename_i yes
            rw [if_pos yes]
            apply continuations_mono _ _ _ seeds _ _ hr
            first | exact List.nil_subset _ | simpa using hs
          · contradiction

theorem split_step (d : Graph) (productionList : ProductionEntries) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) :
    r ∈ step (splitProductions d productionList) d prior v ↔ r ∈ step productionList d prior v := by
  simp only [step, splitProductions, List.mem_eraseDups, List.mem_flatMap]
  constructor
  · rintro ⟨⟨w,q⟩, ⟨⟨u,p⟩, hp, hq⟩, hr⟩
    split at hq
    · rename_i permitted
      obtain ⟨q', hq', eq⟩ := List.mem_map.mp hq
      cases eq
      dsimp only at hr
      split at hr
      · rename_i same
        have same' := beq_iff_eq.mp same
        subst u
        have auth := atom_authorized d v p q permitted hq'
        refine ⟨(v,p), hp, ?_⟩
        simpa only [beq_self_eq_true, if_true, contribution, permitted,
          ← atom_step] using (show ∃ q ∈ atoms p,
            r ∈ DLDS.Flow.ProductionFlow.step (spec q) prior v from
              ⟨q, hq', by simpa [contribution, auth] using hr⟩)
      · contradiction
    · contradiction
  · rintro ⟨⟨u,p⟩, hp, hr⟩
    dsimp only at hr
    split at hr
    · rename_i same
      have same' := beq_iff_eq.mp same
      subst u
      unfold contribution at hr
      split at hr
      · rename_i permitted
        obtain ⟨q,hq,produced⟩ := (atom_step p prior v r).mp hr
        refine ⟨(v,q), ⟨(v,p), hp, ?_⟩, ?_⟩
        · simp only [permitted, if_true, List.mem_map]; exact ⟨q,hq,rfl⟩
        · simp [contribution, atom_authorized d v p q permitted hq, produced]
      · contradiction
    · contradiction

def normalize (d : Graph) (productionList : ProductionEntries) : ProductionEntries := (splitProductions d productionList).eraseDups

theorem productionList_step_setEq (d : Graph) (a b : ProductionEntries)
    (eqv : ∀ entry, entry ∈ a ↔ entry ∈ b) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) : r ∈ step a d prior v ↔ r ∈ step b d prior v := by
  simp only [step, List.mem_eraseDups, List.mem_flatMap]
  simp_rw [eqv]

theorem normalize_step (d : Graph) (productionList : ProductionEntries) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) :
    r ∈ step (normalize d productionList) d prior v ↔ r ∈ step productionList d prior v := by
  rw [productionList_step_setEq d (normalize d productionList) (splitProductions d productionList)
    (fun _ => List.mem_eraseDups) prior v r]
  exact split_step d productionList prior v r

theorem step_prior_setEq (productionList : ProductionEntries) (d : Graph) (left right : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (agree : ∀ v r, r ∈ left v ↔ r ∈ right v) (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) :
    r ∈ step productionList d left v ↔ r ∈ step productionList d right v := by
  simp only [step, List.mem_eraseDups, List.mem_flatMap]
  apply exists_congr
  rintro ⟨u,p⟩
  apply and_congr_right; intro _
  dsimp only
  split
  · unfold contribution
    split
    · exact reference_step_setEq _ _ _ agree _ _
    · rfl
  · rfl


end DLDS.Flow.ProductionRows.Export
