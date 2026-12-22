import DLDS.Compression.Rules.FanChannels
import DLDS.Compression.Rules.FanCone
import DLDS.Flow.MixedDomain.Algebra
import DLDS.Flow.Receiver.PriorityVerification

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
namespace DLDS.Compression.Ancestry.Uniform

def plainRule : Production → Production
  | .hyp _ => .hyp [.plain]
  | .intro a u _ => .intro a u []
  | .elim m n _ => .elim m n []

theorem region_transport (before after : State) (xs : List Vertex)
    (closed : ∀ x∈xs, ∀ p, Selected before.productionList before.graph x p →
      ∀ input∈p.inputs, input.port∈xs)
    (seeds : DLDS.Compression.Fan.SeedEmpty before.productionList before.graph xs)
    (entries : ∀ x∈xs, ∀ p, Selected before.productionList before.graph x p →
      Selected after.productionList after.graph x (plainRule p)) :
    ∀ fuel x, x∈xs → DLDS.Flow.SeedFirstProduction.evaluate before.productionList before.graph fuel x ⊆
      DLDS.Flow.SeedFirstProduction.evaluate after.productionList after.graph fuel x := by
  have empty (fuel x) (hx : x∈xs) (r : _root_.DLDS.Flow.Routes.Route)
      (hr : r∈DLDS.Flow.SeedFirstProduction.evaluate before.productionList before.graph fuel x) : r.2=[] :=
    DLDS.Compression.Fan.cone_words_empty before.productionList before.graph xs closed seeds fuel x hx r
      (DLDS.Flow.SeedFirstProduction.evaluate_subset _ _ fuel x hr)
  intro fuel
  induction fuel with
  | zero => intro x hx r hr; contradiction
  | succ fuel ih =>
    intro x hx r hr
    have outputEmpty := empty (fuel+1) x hx r hr
    apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
    cases (DLDS.Flow.local_iff _ _ _ _ _).mp hr with
    | hyp selected member =>
      have result := DLDS.Flow.Local.hyp (prior := DLDS.Flow.SeedFirstProduction.evaluate after.productionList after.graph fuel)
        (entries x hx _ selected) (List.mem_cons_self ..)
      dsimp only at outputEmpty
      rw [outputEmpty]
      exact result
    | intro selected input crossing word =>
      rename_i a u ss r tail w
      have hx' := closed x hx _ selected u (by simp [Rule.inputs])
      have tail := DLDS.Compression.Fan.empty_cross_tail _ _ _ (empty fuel _ hx' _ input) crossing
      exact .intro (entries x hx _ selected) (ih _ hx' input) crossing
        (by simpa only [DLDS.Flow.SeedFirstProduction.words_nil,List.mem_singleton] using outputEmpty.trans tail.symm)
    | elim selected major minor cm cn word =>
      rename_i m n ss rm rn tail w
      have hm := closed x hx _ selected m (by simp [Rule.inputs])
      have hn := closed x hx _ selected n (by simp [Rule.inputs])
      have tail := DLDS.Compression.Fan.empty_cross_tail _ _ _ (empty fuel _ hm _ major) cm
      exact .elim (entries x hx _ selected) (ih _ hm major) (ih _ hn minor) cm cn
        (by simpa only [DLDS.Flow.SeedFirstProduction.words_nil,List.mem_singleton] using outputEmpty.trans tail.symm)

theorem seeds_empty_of_no_record (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (xs : List Vertex)
    (absent : ∀ x∈xs, ∀ a∈d.PATHS, a.END≠x) : DLDS.Compression.Fan.SeedEmpty productionList d xs := by
  intro x hx q selected seed hs
  have auth := selected.2
  simp only [authorizedB,Bool.and_eq_true] at auth
  have bound := List.all_eq_true.mp auth.2 seed hs
  cases seed with
  | plain => rfl
  | addressed start word =>
    have actual : path start x word∈d.PATHS := by simpa [seedBoundB] using bound
    exact False.elim (absent x hx _ actual rfl)

end DLDS.Compression.Ancestry.Uniform
