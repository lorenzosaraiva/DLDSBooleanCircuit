import DLDS.Flow.FactoredCertificate.Accounting
import DLDS.Flow.FactoredCertificate.Productions
import DLDS.Compression.ContractionScan.Certificate

namespace DLDS.Flow.FactoredCertificate
open Routes
open DLDS.Search.AuthorizedPositions (Position)

def Stored.row (f : Stored) (v : Vertex) : Row :=
  ((f.rows.find? fun e => e.1 == v).map Prod.snd).getD []

/-- The residual words supplied for a single dependency list, across all covering blocks. -/
def wordsFor (bs : Row) (d : Dep) : List ColourPath :=
  (bs.filter fun b => b.dependencies.contains d).flatMap Block.paths

def included (left right : Row) : Bool :=
  left.all fun b => b.dependencies.all fun d =>
    let paths := wordsFor right d
    b.paths.all paths.contains

def equalRoutes (left right : Row) : Bool := included left right && included right left

def rootClosed (r : Row) : Bool :=
  (r.any fun b => !b.dependencies.isEmpty && !b.paths.isEmpty) &&
    r.all fun b => b.dependencies.isEmpty || b.paths.isEmpty ||
      (b.dependencies.all List.isEmpty && b.paths.all List.isEmpty)

def check (xs : ProductionRows.ProductionEntries) (g : Graph) (f : Stored) : Position → Bool
  | .graphIdentity => decide (f.graph = g)
  | .rowKeyOrder => decide (f.rows.map Prod.fst = g.NODES)
  | .structuralDomain => wellFormedB g
  | .productionRow _ v => equalRoutes (f.row v) (producedRow xs f.graph f.row v)
  | .rootDischarge _ v => rootClosed (f.row v)

@[simp] theorem mem_wordsFor (bs : Row) (d : Dep) (p : ColourPath) :
    p ∈ wordsFor bs d ↔ (d,p) ∈ expandRow bs := by
  simp [wordsFor,expandRow,Block.routes,List.mem_filter,List.mem_flatMap]
  grind

theorem included_iff (left right : Row) : included left right = true ↔ expandRow left ⊆ expandRow right := by
  simp only [included,List.all_eq_true,List.contains_iff_mem,mem_wordsFor]
  constructor
  · intro h q hq
    rcases q with ⟨d,p⟩
    obtain ⟨b,hb,hd,hp⟩ := (show ∃ b ∈ left, d ∈ b.dependencies ∧ p ∈ b.paths by
      simpa [expandRow,Block.routes,List.mem_flatMap] using hq)
    exact h b hb _ hd _ hp
  · intro h b hb d hd p hp
    exact h (List.mem_flatMap.mpr ⟨b,hb,List.mem_product.mpr ⟨hd,hp⟩⟩)

theorem equalRoutes_iff (left right : Row) : equalRoutes left right = true ↔
    ∀ q, q ∈ expandRow left ↔ q ∈ expandRow right := by
  simp only [equalRoutes,Bool.and_eq_true,included_iff]
  exact ⟨fun ⟨l,r⟩ q => ⟨@l q,@r q⟩, fun h => ⟨fun _ hq => (h _).mp hq,fun _ hq => (h _).mpr hq⟩⟩

theorem expand_row (f : Stored) (v : Vertex) : Certificate.row (expand f) v = expandRow (f.row v) := by
  rcases f with ⟨g,rows⟩
  induction rows with
  | nil => rfl
  | cons e es ih =>
    rcases e with ⟨u,r⟩
    by_cases h : u = v <;>
      simp [expand,Certificate.row,Kernel.lookup,Routes.Rows.lookup?,Stored.row,h] at ih ⊢ <;> assumption

theorem rootClosed_iff (r : Row) : rootClosed r = true ↔
    expandRow r ≠ [] ∧ ∀ q ∈ expandRow r, q.1 = [] ∧ q.2 = [] := by
  have live : (r.any fun b => !b.dependencies.isEmpty && !b.paths.isEmpty) = true ↔ expandRow r ≠ [] := by
    simp only [List.any_eq_true,Bool.and_eq_true,Bool.not_eq_true',List.isEmpty_eq_false_iff]
    constructor
    · rintro ⟨b,hb,hd,hp⟩
      obtain ⟨d,hd⟩ := List.exists_mem_of_ne_nil _ hd
      obtain ⟨p,hp⟩ := List.exists_mem_of_ne_nil _ hp
      exact List.ne_nil_of_mem (List.mem_flatMap.mpr ⟨b,hb,pair_mem_product.mpr ⟨hd,hp⟩⟩ : (d,p) ∈ expandRow r)
    · intro h
      obtain ⟨⟨d,p⟩,hq⟩ := List.exists_mem_of_ne_nil _ h
      obtain ⟨b,hb,hd,hp⟩ := (show ∃ b ∈ r, d ∈ b.dependencies ∧ p ∈ b.paths by
        simpa [expandRow, Block.routes,List.mem_flatMap] using hq)
      exact ⟨b,hb,List.ne_nil_of_mem hd,List.ne_nil_of_mem hp⟩
  simp only [rootClosed,Bool.and_eq_true,live,List.all_eq_true,Bool.or_eq_true,List.isEmpty_iff]
  apply and_congr_right
  intro _
  constructor
  · intro h
    rintro ⟨d,p⟩ hm
    obtain ⟨b,hb,hd,hp⟩ := (show ∃ b ∈ r, d ∈ b.dependencies ∧ p ∈ b.paths by
      simpa [expandRow,Block.routes,List.mem_flatMap] using hm)
    rcases h b hb with (he|he)|hs
    · simp [he] at hd
    · simp [he] at hp
    · exact ⟨hs.1 d hd, hs.2 p hp⟩
  · intro h b hb
    by_cases hd : b.dependencies = []
    · exact Or.inl (Or.inl hd)
    by_cases hp : b.paths = []
    · exact Or.inl (Or.inr hp)
    obtain ⟨d,hd⟩ := List.exists_mem_of_ne_nil _ hd
    obtain ⟨p,hp⟩ := List.exists_mem_of_ne_nil _ hp
    exact Or.inr ⟨fun x hx => (h (x,p) (List.mem_flatMap.mpr ⟨b,hb,pair_mem_product.mpr ⟨hx,hp⟩⟩)).1,
      fun y hy => (h (d,y) (List.mem_flatMap.mpr ⟨b,hb,pair_mem_product.mpr ⟨hd,hy⟩⟩)).2⟩

/-- The route-set equation is independent of order and repetitions in a block presentation. -/
theorem production_check_iff (xs : ProductionRows.ProductionEntries) (g : Graph) (f : Stored)
    (slot : Nat) (v : Vertex) :
    check xs g f (.productionRow slot v) = true ↔
      ∀ q, q ∈ Certificate.row (expand f) v ↔
        q ∈ Certificate.expectedRow (ProductionRows.kernel xs) (expand f) v := by
  simp only [check,equalRoutes_iff,Certificate.expectedRow,ProductionRows.kernel,
    funext (expand_row f), Function.comp_def]
  exact forall_congr' fun q => iff_congr Iff.rfl (producedRow_membership xs f.graph f.row v q)
end DLDS.Flow.FactoredCertificate
