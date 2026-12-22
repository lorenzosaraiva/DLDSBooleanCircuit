import DLDS.Compression.Rules.Fan
import DLDS.Flow.Routes.Route.Algebra

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
namespace DLDS.Compression.Fan

inductive Chain (d : Graph) : Vertex → Vertex → Prop
  | refl (x) : Chain d x x
  | step (e : Deduction) (member : e∈d.EDGES) (rest : Chain d e.END target) : Chain d e.START target

theorem chain_predecessor_closed (d : Graph) (xs : List Vertex)
    (closed : ∀ e∈d.EDGES, e.END∈xs → e.START∈xs)
    (h : Chain d x y) (last : y∈xs) : x∈xs := by
  induction h with
  | refl => exact last
  | step e member rest ih => exact closed e member (ih last)

theorem pureCone_closed (s : State) (v : Vertex) (clean : pureConeB s v=true) :
    ∀ e∈s.graph.EDGES, e.END∈cone s.graph s.graph.NODES.length v →
      e.START∈cone s.graph s.graph.NODES.length v := by
  intro e he hend
  simp only [pureConeB,Bool.and_eq_true] at clean
  have checks := clean.1
  have atEnd := List.all_eq_true.mp checks e.END hend
  have incoming : e∈Graph.neighborhood.incoming e.END s.graph := by
    rw [incoming_eq_filter]; exact List.mem_filter.mpr ⟨he,by simp⟩
  have edgeCheck := List.all_eq_true.mp atEnd e incoming
  simp only [Bool.and_eq_true,List.contains_iff_mem,beq_iff_eq] at edgeCheck
  exact edgeCheck.1

theorem cone_self (d : Graph) (n : Nat) (v : Vertex) : v∈cone d n v := by
  cases n <;> simp [cone]

theorem no_transit_ancestry (s : State) (v : Vertex) (clean : pureConeB s v=true)
    (a : Ancestral) (member : a∈s.graph.PATHS) (reaches : Chain s.graph a.END v) : a.END=v := by
  have inside := chain_predecessor_closed s.graph _ (pureCone_closed s v clean) reaches (cone_self _ _ _)
  simp only [pureConeB,Bool.and_eq_true] at clean
  have checks := List.all_eq_true.mp clean.2 a member
  simpa [inside] using checks

def SeedEmpty (productionList : ProductionEntries) (d : Graph) (xs : List Vertex) : Prop :=
  ∀ x∈xs, ∀ p, Selected productionList d x p → ∀ seed∈p.seeds, seed.word=[]

theorem cone_words_empty (productionList : ProductionEntries) (d : Graph) (xs : List Vertex)
    (closed : ∀ x∈xs, ∀ p, Selected productionList d x p → ∀ input∈p.inputs, input.port∈xs)
    (seeds : SeedEmpty productionList d xs) :
    ∀ fuel x, x∈xs → ∀ r∈evaluate productionList d fuel x, r.2=[] := by
  have crossed (u : Use Vertex) (r : _root_.DLDS.Flow.Routes.Route) (tail : ColourPath)
      (empty : r.2=[]) (crossing : cross u r=some tail) : tail=[] := by
    unfold cross at crossing
    split at crossing
    · simp only [consume,empty] at crossing
      split at crossing
      · exact (Option.some.inj crossing).symm
      · contradiction
    · contradiction
  have continuation (ss : List (Seed Vertex)) (allEmpty : ∀ s∈ss, s.word=[])
      (b : Bool) (w : ColourPath) (hw : w∈continuations b [] ss) : w=[] := by
    simp only [continuations,List.mem_cons] at hw
    rcases hw with eq | hw
    · exact eq
    · split at hw
      · obtain ⟨s,hs,rfl⟩ := List.mem_map.mp hw; exact allEmpty s hs
      · contradiction
  intro fuel
  induction fuel with
  | zero => intro x hx r hr; contradiction
  | succ fuel ih =>
    intro x hx r hr
    cases (mem_step_iff _ _ _ _ _).mp hr with
    | hyp selected member => exact seeds x hx _ selected _ member
    | intro selected input crossing word =>
      have empty := ih _ (closed x hx _ selected _ (by simp [Rule.inputs])) _ input
      have tail := crossed _ _ _ empty crossing
      subst_vars
      exact continuation _ (seeds x hx _ selected) _ _ word
    | elim selected major minor cm cn word =>
      have empty := ih _ (closed x hx _ selected _ (by simp [Rule.inputs])) _ major
      have tail := crossed _ _ _ empty cm
      subst_vars
      exact continuation _ (seeds x hx _ selected) _ _ word

end DLDS.Compression.Fan
