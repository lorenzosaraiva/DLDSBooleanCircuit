import DLDS.Flow.Routes.Route.Algebra
import DLDS.Flow.Readings.Checker.Readings.TreeStructure

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Certificate.Local DLDS.Flow.ReadingTrees
open DLDS.Flow.RouteIndexedMultiToken
namespace DLDS.Flow.ProductionReadings
open DLDS.Flow.ProductionRows

def seedRecord (v : Vertex) : Seed Vertex → Option Ancestral
  | .plain => none
  | .addressed start word => some (path start v word)

/-- The reading `k`, built from entries of the table, produces the route `r` at its vertex. -/
inductive Yields (productionList : ProductionEntries) (d : Graph) : ReadingTree → _root_.DLDS.Flow.Routes.Route → Prop where
  | source (selected : Selected productionList d v (.hyp seeds)) (member : seed ∈ seeds) :
      Yields productionList d (.source v (seedRecord v seed)) (_root_.DLDS.Flow.normalizeDep [v.FORMULA],seed.word)
  | slot (prior : Yields productionList d k r) : Yields productionList d (.slot (vertex k) n k) r
  | introduction (selected : Selected productionList d v (.intro a u seeds))
      (prior : Yields productionList d k r) (place : vertex k = u.port)
      (crossing : cross u r = some tail) :
      Yields productionList d (.introduction v (u.edge id v) k) (depRemove r.1 a,tail)
  | mixedIntroduction (selected : Selected productionList d v (.intro a u seeds))
      (prior : Yields productionList d k r) (place : vertex k = u.port)
      (crossing : cross u r = some tail) :
      Yields productionList d (.mixedIntroduction v (u.edge id v) k) (depRemove r.1 a,tail)
  | introReseed (selected : Selected productionList d v (.intro a u seeds))
      (prior : Yields productionList d k r) (place : vertex k = u.port)
      (crossing : cross u r = some []) (zero : u.colour = 0)
      (member : Seed.addressed start word ∈ seeds) :
      Yields productionList d (.introReseed v (u.edge id v) (path start v word) k)
        (depRemove r.1 a,word)
  | elimination (selected : Selected productionList d v (.elim major minor seeds))
      (left : Yields productionList d km rm) (right : Yields productionList d kn rn)
      (majorPlace : vertex km = major.port) (minorPlace : vertex kn = minor.port)
      (majorCross : cross major rm = some tail) (minorCross : cross minor rn = some tail) :
      Yields productionList d (.elimination v major.port minor.port (minor.edge id v)
        (major.edge id v) kn km) (mergeDependencies rn.1 rm.1,tail)
  | elimReseed (selected : Selected productionList d v (.elim major minor seeds))
      (left : Yields productionList d km rm) (right : Yields productionList d kn rn)
      (majorPlace : vertex km = major.port) (minorPlace : vertex kn = minor.port)
      (majorCross : cross major rm = some []) (minorCross : cross minor rn = some [])
      (majorZero : major.colour = 0) (minorZero : minor.colour = 0)
      (member : Seed.addressed start word ∈ seeds) :
      Yields productionList d (.elimReseed v major.port minor.port (minor.edge id v)
        (major.edge id v) (path start v word) kn km) (mergeDependencies rn.1 rm.1,word)

/-- A reading of the table ends at the vertex. -/
def occurrenceAt (productionList : ProductionEntries) (d : Graph) (v : Vertex) (k : ReadingTree) : Prop :=
  vertex k = v ∧ ∃ r, Yields productionList d k r

/-- Every root has a reading, and every reading that ends at a root produces a closed route. -/
def verdict (productionList : ProductionEntries) (d : Graph) : Prop :=
  (∀ v ∈ d.NODES, (Graph.neighborhood.outgoing v d).isEmpty = true →
    ∃ k, occurrenceAt productionList d v k) ∧
  ∀ v ∈ d.NODES, (Graph.neighborhood.outgoing v d).isEmpty = true →
    ∀ k r, vertex k = v → Yields productionList d k r → r.1 = [] ∧ r.2 = []

theorem continuation_cases (h : w ∈ continuations zero tail seeds) :
    w = tail ∨ zero = true ∧ tail = [] ∧ ∃ seed ∈ seeds, seed.word = w := by
  simp only [continuations,List.mem_cons] at h
  rcases h with same | extra
  · exact Or.inl same
  · split at extra
    · rename_i enabled
      have facts : zero = true ∧ tail = [] := by simpa using enabled
      exact Or.inr ⟨facts.1,facts.2,List.mem_map.mp extra⟩
    · contradiction

theorem intro_reading (selected : Selected productionList d v (.intro a u seeds))
    (prior : Yields productionList d k r) (place : vertex k = u.port)
    (crossing : cross u r = some tail)
    (word : w ∈ continuations (u.colour == 0) tail seeds) :
    ∃ key, vertex key = v ∧ Yields productionList d key (depRemove r.1 a,w) := by
  rcases continuation_cases word with rfl | ⟨zero,rfl,seed,member,rfl⟩
  · exact ⟨_,rfl,.introduction selected prior place crossing⟩
  · cases seed with
    | plain => exact ⟨_,rfl,.introduction selected prior place crossing⟩
    | addressed start word =>
      exact ⟨_,rfl,.introReseed selected prior place crossing (by simpa using zero) member⟩

theorem elim_reading (selected : Selected productionList d v (.elim major minor seeds))
    (left : Yields productionList d km rm) (right : Yields productionList d kn rn)
    (majorPlace : vertex km = major.port) (minorPlace : vertex kn = minor.port)
    (majorCross : cross major rm = some tail) (minorCross : cross minor rn = some tail)
    (word : w ∈ continuations (major.colour == 0 && minor.colour == 0) tail seeds) :
    ∃ key, vertex key = v ∧ Yields productionList d key (mergeDependencies rn.1 rm.1,w) := by
  rcases continuation_cases word with rfl | ⟨zero,rfl,seed,member,rfl⟩
  · exact ⟨_,rfl,.elimination selected left right majorPlace minorPlace majorCross minorCross⟩
  · cases seed with
    | plain =>
      exact ⟨_,rfl,.elimination selected left right majorPlace minorPlace majorCross minorCross⟩
    | addressed start word =>
      have z : major.colour = 0 ∧ minor.colour = 0 := by simpa using zero
      exact ⟨_,rfl,.elimReseed selected left right majorPlace minorPlace
        majorCross minorCross z.1 z.2 member⟩

theorem evaluateAt_payload (productionList : ProductionEntries) (d : Graph) (fuel : Nat) (v : Vertex)
    (r : _root_.DLDS.Flow.Routes.Route) (member : r ∈ evaluate productionList d fuel v) :
    ∃ key, vertex key = v ∧ Yields productionList d key r := by
  induction fuel generalizing v r with
  | zero => contradiction
  | succ fuel ih =>
    cases (mem_step_iff _ _ _ _ _).mp member with
    | hyp selected seedMember => exact ⟨_,rfl,.source selected seedMember⟩
    | intro selected input crossing word =>
      obtain ⟨key,place,prior⟩ := ih _ _ input
      exact intro_reading selected prior place crossing word
    | elim selected left right majorCross minorCross word =>
      obtain ⟨km,majorPlace,pm⟩ := ih _ _ left
      obtain ⟨kn,minorPlace,pn⟩ := ih _ _ right
      exact elim_reading selected pm pn majorPlace minorPlace majorCross minorCross word

theorem evaluate_mono (productionList : ProductionEntries) (d : Graph) (fuel next : Nat) (le : fuel ≤ next)
    (v : Vertex) : evaluate productionList d fuel v ⊆ evaluate productionList d next v := by
  have one : ∀ fuel v, evaluate productionList d fuel v ⊆ evaluate productionList d (fuel+1) v := by
    intro fuel
    induction fuel with
    | zero => intro v r h; contradiction
    | succ fuel ih => exact step_mono productionList d _ _ ih
  induction le with
  | refl => exact fun _ h => h
  | step le ih => exact fun _ h => one _ _ (ih h)

theorem payload_eventually (h : Yields productionList d k r) :
    ∃ fuel, ∀ next, fuel ≤ next → r ∈ evaluate productionList d next (vertex k) := by
  suffices ∃ fuel, r ∈ evaluate productionList d fuel (vertex k) from by
    obtain ⟨fuel,member⟩ := this
    exact ⟨fuel,fun next le => evaluate_mono productionList d fuel next le _ member⟩
  induction h with
  | source selected member =>
    exact ⟨1,(mem_step_iff _ _ _ _ _).mpr (.hyp selected member)⟩
  | slot _ ih => exact ih
  | introduction selected _ place crossing ih
  | mixedIntroduction selected _ place crossing ih =>
    obtain ⟨fuel,member⟩ := ih
    exact ⟨fuel+1,(mem_step_iff _ _ _ _ _).mpr
      (.intro selected (place ▸ member) crossing (by simp [continuations]))⟩
  | introReseed selected _ place crossing zero seed ih =>
    obtain ⟨fuel,member⟩ := ih
    exact ⟨fuel+1,(mem_step_iff _ _ _ _ _).mpr
      (.intro selected (place ▸ member) crossing (by
        simp [continuations,zero]; exact Or.inr ⟨_,seed,rfl⟩))⟩
  | elimination selected _ _ majorPlace minorPlace majorCross minorCross ihm ihn =>
    obtain ⟨fm,hm⟩ := ihm
    obtain ⟨fn,hn⟩ := ihn
    exact ⟨max fm fn+1,(mem_step_iff _ _ _ _ _).mpr (.elim selected
      (majorPlace ▸ evaluate_mono _ _ _ _ (Nat.le_max_left _ _) _ hm)
      (minorPlace ▸ evaluate_mono _ _ _ _ (Nat.le_max_right _ _) _ hn)
      majorCross minorCross (by simp [continuations]))⟩
  | elimReseed selected _ _ majorPlace minorPlace majorCross minorCross mz nz seed ihm ihn =>
    obtain ⟨fm,hm⟩ := ihm
    obtain ⟨fn,hn⟩ := ihn
    exact ⟨max fm fn+1,(mem_step_iff _ _ _ _ _).mpr (.elim selected
      (majorPlace ▸ evaluate_mono _ _ _ _ (Nat.le_max_left _ _) _ hm)
      (minorPlace ▸ evaluate_mono _ _ _ _ (Nat.le_max_right _ _) _ hn)
      majorCross minorCross (by
        simp [continuations,mz,nz]; exact Or.inr ⟨_,seed,rfl⟩))⟩

end DLDS.Flow.ProductionReadings
