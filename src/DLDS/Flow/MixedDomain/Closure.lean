import DLDS.Flow.MixedDomain.Algebra

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow

def WordFit (d : Graph) : Prop := ∀ a ∈ d.PATHS, a.COLOURS.length ≤ a.END.LEVEL

theorem cross_length (u : Use Vertex) (r : _root_.DLDS.Flow.Routes.Route) (tail : ColourPath)
    (crosses : cross u r=some tail) :
    (r.2=[] ∧ tail=[]) ∨ r.2.length=tail.length+1 := by
  rcases r with ⟨dep,word⟩
  unfold cross at crosses
  split at crosses
  · cases word with
    | nil =>
      by_cases zero : u.colour=0
      · simp [consume,zero] at crosses
        exact Or.inl ⟨rfl,crosses⟩
      · simp [consume,zero] at crosses
    | cons n rest =>
      by_cases same : u.colour=n
      · simp [consume,same] at crosses
        subst tail
        exact Or.inr rfl
      · simp [consume,same] at crosses
  · contradiction

theorem selected_seed_fit {xs : DLDS.Flow.ProductionRows.ProductionEntries} {d : Graph} {v : Vertex}
    {p : DLDS.Flow.ProductionRows.Production} (fit : WordFit d) (selected : Selected xs d v p)
    (seed : Seed Vertex) (member : seed∈p.seeds) : seed.word.length≤v.LEVEL := by
  have auth := selected.2
  simp only [DLDS.Flow.ProductionRows.authorizedB,Bool.and_eq_true] at auth
  have bound := List.all_eq_true.mp auth.2 seed member
  cases seed with
  | plain => simp [Seed.word]
  | addressed start word =>
    have actual : path start v word∈d.PATHS := by simpa [DLDS.Flow.ProductionRows.seedBoundB] using bound
    exact fit _ actual

theorem selected_use_level {xs : DLDS.Flow.ProductionRows.ProductionEntries} {d : Graph} {v : Vertex}
    {p : DLDS.Flow.ProductionRows.Production} (levels : _root_.DLDS.Flow.UnitLevels d) (selected : Selected xs d v p)
    (u : Use Vertex) (member : u∈p.inputs) : u.port.LEVEL=v.LEVEL+1 := by
  have auth := selected.2
  simp only [DLDS.Flow.ProductionRows.authorizedB,Bool.and_eq_true] at auth
  have incoming := of_decide_eq_true (List.all_eq_true.mp auth.1.2 u member)
  exact levels _ (mem_incoming_mem_edges v d incoming)

theorem bounded_words (e z : Bool) (tail : ColourPath) (seeds : List (Seed Vertex)) (n : Nat)
    (short : tail.length≤n) (fit : ∀ s∈seeds,s.word.length≤n)
    (w : ColourPath) (member : w∈DLDS.Flow.SeedFirstProduction.words e z tail seeds) : w.length≤n := by
  have prior := DLDS.Flow.SeedFirstProduction.words_subset e z tail seeds member
  simp only [continuations,List.mem_cons] at prior
  rcases prior with rfl | seeded
  · exact short
  · split at seeded
    · obtain ⟨s,hs,rfl⟩ := List.mem_map.mp seeded
      exact fit s hs
    · contradiction

theorem evaluate_word_length (xs : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph)
    (levels : _root_.DLDS.Flow.UnitLevels d) (fit : WordFit d) :
    ∀ fuel v r, r∈_root_.DLDS.Flow.evaluateSeedFirst xs d fuel v → r.2.length≤v.LEVEL := by
  intro fuel
  induction fuel with
  | zero => intro v r h; contradiction
  | succ fuel ih =>
    intro v r h
    cases (local_iff xs d _ v r).mp h with
    | hyp selected member => exact selected_seed_fit fit selected _ member
    | intro selected input crossing word =>
      apply bounded_words _ _ _ _ _ _ (fun s hs=>selected_seed_fit fit selected s hs) _ word
      have before := ih _ _ input
      have level := selected_use_level levels selected _ (List.mem_singleton_self _)
      rcases cross_length _ _ _ crossing with ⟨_,empty⟩ | length
      · simp [empty]
      · omega
    | elim selected left right majorCross minorCross word =>
      apply bounded_words _ _ _ _ _ _ (fun s hs=>selected_seed_fit fit selected s hs) _ word
      have before := ih _ _ left
      have level := selected_use_level levels selected _ (List.mem_cons_self ..)
      rcases cross_length _ _ _ majorCross with ⟨_,empty⟩ | length
      · simp [empty]
      · omega

theorem level_zero_words (xs : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph)
    (levels : _root_.DLDS.Flow.UnitLevels d) (fit : WordFit d) (v : Vertex) (zero : v.LEVEL=0)
    (fuel : Nat) (r : _root_.DLDS.Flow.Routes.Route) (member : r∈_root_.DLDS.Flow.evaluateSeedFirst xs d fuel v) : r.2=[] := by
  have h := evaluate_word_length xs d levels fit fuel v r member
  exact List.length_eq_zero_iff.mp (by omega)


end DLDS.Flow
