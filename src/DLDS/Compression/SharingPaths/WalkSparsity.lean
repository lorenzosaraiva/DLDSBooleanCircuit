import DLDS.Compression.SharingFamily.Uniform.Fresh

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.Ancestry DLDS.Compression.Ancestry.Uniform
namespace DLDS.Size.SharingPaths

def ZeroIntoCollapsed (d : Graph) : Prop :=
  ∀ e ∈ d.EDGES, e.END.COLLAPSED = true →
    e.START.COLLAPSED = true ∧ e.COLOUR = 0

def FreshZero (d : Graph) : Prop :=
  ∀ e ∈ d.EDGES, e.START.COLLAPSED = false → e.COLOUR = 0

theorem walk_zero_from_fresh {d : Graph} (incoming : ZeroIntoCollapsed d)
    (fresh : FreshZero d) {x z : Vertex} {word : ColourPath}
    (walk : DLDS.Flow.AuthorizedColourWalk.Walk d x word z) (flag : x.COLLAPSED = false) :
    word.filter (· != 0) = [] := by
  induction walk with
  | nil => rfl
  | @cons e word z he tail ih =>
    have colour := fresh e he flag
    have next : e.END.COLLAPSED = false := by
      cases h : e.END.COLLAPSED with
      | false => rfl
      | true => have impossible := (incoming e he h).1; simp_all
    simp [colour, ih next]

theorem walk_nonzero_count {d : Graph} (incoming : ZeroIntoCollapsed d)
    (fresh : FreshZero d) {x z : Vertex} {word : ColourPath}
    (walk : DLDS.Flow.AuthorizedColourWalk.Walk d x word z) :
    (word.filter (· != 0)).length ≤ 1 := by
  induction walk with
  | nil => simp
  | @cons e word z he tail ih =>
    by_cases colour : e.COLOUR = 0
    · simpa [colour] using ih
    · have next : e.END.COLLAPSED = false := by
        cases h : e.END.COLLAPSED with
        | false => rfl
        | true => exact False.elim (colour (incoming e he h).2)
      have zero := walk_zero_from_fresh incoming fresh tail next
      simp [colour,zero]

theorem walk_colours {d : Graph} (colours : ∀ e ∈ d.EDGES, e.COLOUR ≤ 2)
    {x z : Vertex} {word : ColourPath}
    (walk : DLDS.Flow.AuthorizedColourWalk.Walk d x word z) : ∀ c ∈ word, c ≤ 2 := by
  induction walk with
  | nil => simp
  | @cons e word z he tail ih =>
    intro c hc
    rcases List.mem_cons.mp hc with rfl | ht
    · exact colours e he
    · exact ih c ht


def IncomingPeers (d : Graph) : Prop :=
  ∀ e ∈ d.EDGES, e.END.COLLAPSED = true →
    (e.START.COLLAPSED = false ∨ e.COLOUR ≠ 0) →
    ∃ f ∈ d.EDGES, f.END = e.END ∧ f.START ≠ e.START ∧
      f.START.FORMULA = e.START.FORMULA

end DLDS.Size.SharingPaths

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.Ancestry DLDS.Compression.Ancestry.Uniform
namespace DLDS.Size.SharingPaths

theorem zero_incoming_of_complete (d : Graph) (levels : _root_.DLDS.Flow.UnitLevels d)
    (attached : DLDS.Compression.SimpleFusion.Attached d) (normal : DLDS.Compression.Adaptive.Normal d)
    (peers : IncomingPeers d) : ZeroIntoCollapsed d := by
  intro e he collapsed
  have noBad : ¬ (e.START.COLLAPSED = false ∨ e.COLOUR ≠ 0) := by
    intro bad
    obtain ⟨f,hf,target,different,formula⟩ := peers e he collapsed bad
    have el := levels e he
    have fl := levels f hf
    have equal : f.START.LEVEL = e.START.LEVEL := by rw [target] at fl; omega
    exact different ((DLDS.Compression.Adaptive.normal_iff d).mp normal
      f.START (attached f hf).1 e.START (attached e he).1 equal formula)
  constructor
  · cases flag : e.START.COLLAPSED with
    | true => rfl
    | false => exact False.elim (noBad (Or.inl flag))
  · by_contra positive
    exact noBad (Or.inr positive)

theorem fresh_zero_of_ports (d : Graph) (attached : DLDS.Compression.SimpleFusion.Attached d)
    (ports : FreshPorts d) : FreshZero d := by
  intro e he flag
  exact (ports e.START (attached e he).1 flag).1 e he rfl |>.1


end DLDS.Size.SharingPaths

end
