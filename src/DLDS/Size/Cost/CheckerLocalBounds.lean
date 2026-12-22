import DLDS.Size.Cost.CheckerAuthorization
import DLDS.Size.Cost.CheckerProduction

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost DLDS.Size.VerifyCost DLDS.Flow.Certificate
namespace DLDS.Size.CheckerCost

theorem seed_word_size (s : Seed Vertex) : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral s.word ≤ DLDS.Encoding.BitCost.Cost.seed s := by
  cases s <;> simp [Seed.word,DLDS.Encoding.BitCost.Cost.seed,DLDS.Encoding.BitCost.Cost.list,DLDS.Encoding.BitCost.Cost.numeral]

theorem words_payload (e z : Bool) (tail : ColourPath) (ss : List (Seed Vertex)) (K : Nat)
    (ht : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral tail ≤ K) (hs : ∀ s ∈ ss, DLDS.Encoding.BitCost.Cost.seed s ≤ K)
    (w : ColourPath) (hw : w ∈ DLDS.Flow.SeedFirstProduction.words e z tail ss) :
    DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral w ≤ K := by
  have h := DLDS.Flow.SeedFirstProduction.words_subset e z tail ss hw
  simp only [continuations,List.mem_cons] at h
  rcases h with rfl | h
  · exact ht
  · split at h
    · obtain ⟨s,hs',rfl⟩ := List.mem_map.mp h
      exact (seed_word_size s).trans (hs s hs')
    · contradiction


theorem literal_dedup {α : Type} (w : α → Nat) [BEq α] (xs : List α) :
    DLDS.Encoding.BitCost.Cost.list w xs.eraseDups ≤ DLDS.Encoding.BitCost.Cost.list w xs := by
  have hs := mass_dedup w xs
  have hn := Nat.size_le_size (DLDS.Search.Circuit.eraseDups_length_le xs)
  unfold DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral mass at *; omega

theorem literal_uniform (w : α → Nat) (xs : List α) (L W : Nat)
    (hl : xs.length ≤ L) (hw : ∀ x ∈ xs, w x ≤ W) :
    DLDS.Encoding.BitCost.Cost.list w xs ≤ (W+2)*L+1 := by
  have sum : (xs.map w).sum ≤ xs.length*W := by
    induction xs with
    | nil => simp
    | cons x xs ih =>
      have hx := hw x (by simp)
      have ht := ih (by simp only [List.length_cons] at hl; omega) (fun y hy => hw y (by simp [hy]))
      simp only [List.map_cons,List.sum_cons,List.length_cons]; nlinarith
  have sz := DLDS.Encoding.BitCost.Decode.size_self xs.length
  unfold DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral
  have mul := Nat.mul_le_mul_left (W+2) hl
  nlinarith

def lookupBudget (K : Nat) := K*(64*K+8)+8
def rawBudget (K : Nat) :=
  K*(16+64*K+authorizationBudget K+productionBudget K (lookupBudget K)+8*(K+1)^3+8)+8
def rawCount (K : Nat) := (K+1)^4
def payloadBudget (K : Nat) := (8*(K+1)+2)*rawCount K+1
def stepBudget (K : Nat) :=
  8+rawBudget K+(rawCount K+1)^2*(1024*(K+1)+32)
def equationBudget (K : Nat) :=
  8+lookupBudget K+stepBudget K+72*(1+K+payloadBudget K)
def localBudget (K : Nat) := K*(equationBudget (K+1)+8)+8

theorem package_stored_size (p : DLDS.Package) (v : Vertex) :
    DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.route (_root_.DLDS.Flow.Certificate.row p.certificate v) ≤ DLDS.Encoding.BitCost.Cost.package p+1 := by
  have := stored_size p.certificate v
  unfold DLDS.Encoding.BitCost.Cost.package; omega

theorem package_lookup_bound (p : DLDS.Package) (v : Vertex) (K : Nat)
    (pk : DLDS.Encoding.BitCost.Cost.package p+1 ≤ K) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) :
    (lookupRun p.certificate.rows v).2 ≤ lookupBudget K := by
  have nl := list_count DLDS.Encoding.BitCost.Cost.row (fun e => by unfold DLDS.Encoding.BitCost.Cost.row DLDS.Encoding.BitCost.Cost.vertex; omega) p.certificate.rows
  have n : p.certificate.rows.length ≤ K := by unfold DLDS.Encoding.BitCost.Cost.package DLDS.Encoding.BitCost.Cost.certificate DLDS.Encoding.BitCost.Cost.list at pk; omega
  apply (lookup_bound p.certificate.rows v K hv (by
    intro e he; have := member_cost DLDS.Encoding.BitCost.Cost.row p.certificate.rows e he
    simp only [DLDS.Encoding.BitCost.Cost.row] at this
    unfold DLDS.Encoding.BitCost.Cost.package DLDS.Encoding.BitCost.Cost.certificate at pk; omega)).trans
  unfold lookupBudget; gcongr


theorem package_rows_length (p : DLDS.Package) (K : Nat)
    (pk : DLDS.Encoding.BitCost.Cost.package p+1 ≤ K) (u : Vertex) : (_root_.DLDS.Flow.Certificate.row p.certificate u).length ≤ K := by
  have rr := row_routes p.certificate.rows u
  dsimp only [_root_.DLDS.Flow.Certificate.row]
  unfold DLDS.Encoding.BitCost.Cost.package DLDS.Encoding.BitCost.Cost.certificate at pk; omega

theorem package_rows_payload (p : DLDS.Package) (K : Nat)
    (pk : DLDS.Encoding.BitCost.Cost.package p+1 ≤ K) (u : Vertex) (r : _root_.DLDS.Flow.Routes.Route) (hr : r ∈ _root_.DLDS.Flow.Certificate.row p.certificate u) :
    DLDS.Encoding.BitCost.Cost.route r ≤ K := ((member_cost _ _ _ hr).trans (package_stored_size p u)).trans pk


theorem localBudget_mono : Monotone localBudget := by
  intro a b h
  unfold localBudget equationBudget lookupBudget stepBudget rawBudget rawCount
    payloadBudget authorizationBudget useBudget seedBudget productionBudget trialBudget
    crossBudget normalBudget
  unfold lookupBudget rawCount
  gcongr

end DLDS.Size.CheckerCost
