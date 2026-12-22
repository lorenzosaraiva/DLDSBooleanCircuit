import DLDS.Flow.Certificate.CrossCertificate.FilterBounds
import DLDS.Flow.Certificate.MixedPositions
import Mathlib.Data.Finset.Sort
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

namespace DLDS.Flow.FactoredCertificate

open Routes

/-- A rectangle in the relation between dependency lists and residual words. -/
structure Block where
  dependencies : List Dep
  paths : List ColourPath
  deriving Repr, DecidableEq

abbrev Row := List Block

structure Stored where
  graph : Graph
  rows : List (Vertex × Row)

def Block.routes (b : Block) : List Route := b.dependencies.product b.paths

def expandRow (r : Row) : List Route := r.flatMap Block.routes

def expand (f : Stored) : Certificate :=
  ⟨f.graph, f.rows.map fun (v,r) => (v, expandRow r)⟩

def rowEntries (r : Row) := (r.map fun b => b.dependencies.length + b.paths.length).sum

def entries (f : Stored) := (f.rows.map fun e => rowEntries e.2).sum

/-- All residual words for this dependency list, in a common order for comparing fibres. -/
def fibre (r : List Route) (d : Dep) : List ColourPath :=
  (((r.filter fun q => q.1 == d).map Prod.snd).toFinset).sort

@[simp] theorem mem_fibre (r : List Route) (d : Dep) (p : ColourPath) :
    p ∈ fibre r d ↔ (d,p) ∈ r := by
  simp [fibre, List.mem_map, List.mem_filter, Prod.exists]

/-- Insert one dependency list into the block with its path fibre, making a block when needed. -/
def insertFibre (d : Dep) (paths : List ColourPath) : Row → Row
  | [] => [⟨[d], paths⟩]
  | b :: rest => if b.paths = paths then { b with dependencies := d :: b.dependencies } :: rest
                 else b :: insertFibre d paths rest

def groupFibres (r : List Route) : List Dep → Row
  | [] => []
  | d :: ds => insertFibre d (fibre r d) (groupFibres r ds)

def factorRow (r : List Route) : Row :=
  if r.isEmpty then [⟨[],[]⟩] else groupFibres r (r.map Prod.fst).dedup

def factor (c : Certificate) : Stored :=
  ⟨c.graph, c.rows.map fun (v,r) => (v, factorRow r)⟩

@[simp] theorem mem_insertFibre (d : Dep) (ps : List ColourPath) (r : Row) (a : Dep) (p : ColourPath) :
    (a,p) ∈ expandRow (insertFibre d ps r) ↔ (a = d ∧ p ∈ ps) ∨ (a,p) ∈ expandRow r := by
  induction r with
  | nil => simp [expandRow, insertFibre, Block.routes]
  | cons b bs ih =>
    by_cases h : b.paths = ps <;>
      simp [insertFibre,h, expandRow, Block.routes,List.mem_product] at ih ⊢ <;> first | tauto | (rw [ih]; tauto)

theorem mem_groupFibres (r : List Route) (ds : List Dep) (a : Dep) (p : ColourPath) :
    (a,p) ∈ expandRow (groupFibres r ds) ↔ a ∈ ds ∧ (a,p) ∈ r := by
  induction ds with
  | nil => simp [groupFibres, expandRow]
  | cons d ds ih =>
    simp only [groupFibres, mem_insertFibre, mem_fibre, ih, List.mem_cons]
    constructor
    · rintro (⟨rfl,h⟩ | ⟨h,h'⟩)
      · exact ⟨Or.inl rfl,h⟩
      · exact ⟨Or.inr h,h'⟩
    · rintro ⟨rfl | h,h'⟩
      · exact Or.inl ⟨rfl,h'⟩
      · exact Or.inr ⟨h,h'⟩

@[simp] theorem factorRow_membership (r : List Route) (q : Route) :
    q ∈ expandRow (factorRow r) ↔ q ∈ r := by
  rcases q with ⟨a,p⟩
  by_cases empty : r = []
  · simp [empty,factorRow,expandRow,Block.routes]
  simp only [factorRow,List.isEmpty_eq_false_iff.mpr empty, Bool.false_eq_true,if_false,mem_groupFibres,List.mem_dedup]
  exact ⟨And.right, fun h => ⟨List.mem_map.mpr ⟨_,h,rfl⟩,h⟩⟩

end DLDS.Flow.FactoredCertificate
