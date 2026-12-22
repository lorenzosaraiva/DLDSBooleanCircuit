import DLDS.Compression.SharingFamily.MUEPhase.Derived.Paths
import DLDS.Compression.SharingFamily.MUEPhase.FreshKinds
import DLDS.Compression.SharingFamily.MUEPhase.Rule.Words

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

def InputsAway (s : State) (u v x : Vertex) : Prop :=
  ∀y,FreshSide u v y → ∀e∈_root_.DLDS.Compression.MixedEliminationContraction.incoming s.graph y,e.START≠x

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_deduction_kinds {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) :
    v.COLLAPSED=false ∧ p.rightKind=.elimination ∧
      p.leftKind=(if u.COLLAPSED then .extended else .elimination) := by
  have raw : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES :=
    (List.mem_filter.mp (List.mem_mergeSort.mp (show (u,v)∈pending .mue s.graph by rw [head]; simp))).1
  have fresh := (trace_selection trace (initial_frame k) (initial_selection k).1 (initial_selection k).2).1 u v raw
  have boundary := DLDS.Flow.Fusion.matched_boundary _ _ _ _ matched
  have right := mue_selected_fresh_elimination trace head v (Or.inr rfl) fresh
  refine ⟨fresh,Option.some.inj (boundary.rightKind.symm.trans right),?_⟩
  cases flag : u.COLLAPSED with
  | true => simpa only [flag,↓reduceIte] using boundary.leftKind
  | false =>
    have left : DLDS.Compression.Contraction.freshKind s.graph u=some p.leftKind := by
      simpa only [flag,↓reduceIte] using boundary.leftKind
    simpa only [flag,↓reduceIte] using Option.some.inj
      (left.symm.trans (mue_selected_fresh_elimination trace head u (Or.inl rfl) flag))

theorem mue_deduction_record_preimage {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (b : Ancestral)
    (member : b∈(deductionGraph s.graph u v p).PATHS) :
    (∃a∈s.graph.PATHS,¬FreshSide u v a.END ∧
      b=DLDS.Compression.Contraction.mapAncestor u v (DLDS.Compression.Contraction.replacement u v) a) ∨
    ∃x,FreshSide u v x ∧ ∃e∈_root_.DLDS.Compression.MixedEliminationContraction.incoming s.graph x,b.END=location u v e.START := by
  have kinds := mue_deduction_kinds trace head p matched
  simp only [deductionGraph,List.mem_eraseDups,records,List.mem_append] at member
  rcases member with (kept|left)|right
  · obtain ⟨a,ha,hb⟩ := List.mem_flatMap.mp kept
    have checks := (DLDS.Compression.SharingFamily.Preservation.and_true.mp (List.mem_filter.mp ha).2)
    have outside : ¬FreshSide u v a.END := by
      rintro ⟨selected,fresh⟩
      rcases selected with left|right
      · have flag : u.COLLAPSED=false := by simpa only [left] using fresh
        have kind : p.leftKind=.elimination := by simpa only [flag,↓reduceIte] using kinds.2.2
        simp [left,kind] at checks
      · simp [right] at checks
    obtain ⟨w,hw,rfl⟩ := List.mem_map.mp hb
    have literal := (mue_deduction_kept_word trace head p matched a (List.mem_filter.mp ha).1 outside w).mp hw
    refine Or.inl ⟨a,(List.mem_filter.mp ha).1,outside,?_⟩
    rw [literal]; cases a; rfl
  · cases flag : u.COLLAPSED with
    | true =>
      have kind : p.leftKind=.extended := by simpa only [flag,↓reduceIte] using kinds.2.2
      simp [side,kind] at left
    | false =>
      have kind : p.leftKind=.elimination := by simpa only [flag,↓reduceIte] using kinds.2.2
      obtain ⟨e,he,ending⟩ := side_derived_endpoint s.graph (location u v) (transportDeduction u v p)
        u p.leftKind (by simp [kind]) b left
      exact Or.inr ⟨u,⟨Or.inl rfl,flag⟩,e,he,ending⟩
  · obtain ⟨e,he,ending⟩ := side_derived_endpoint s.graph (location u v) (transportDeduction u v p)
      v p.rightKind (by simp [kinds.2.1]) b right
    exact Or.inr ⟨v,⟨Or.inr rfl,kinds.1⟩,e,he,ending⟩

theorem mue_deduction_retained_record {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (a : Ancestral)
    (member : a∈s.graph.PATHS) (outside : ¬FreshSide u v a.END) :
    DLDS.Compression.Contraction.mapAncestor u v (DLDS.Compression.Contraction.replacement u v) a∈(deductionGraph s.graph u v p).PATHS := by
  have kinds := mue_deduction_kinds trace head p matched
  have av : a.END≠v := by intro eq; exact outside ⟨Or.inr eq,by simpa only [eq] using kinds.1⟩
  have keep : (p.leftKind==.extended || a.END != u)=true := by
    cases flag : u.COLLAPSED with
    | true => simp [kinds.2.2,flag]
    | false =>
      have au : a.END≠u := by intro eq; exact outside ⟨Or.inl eq,by simpa only [eq] using flag⟩
      simp [au]
  apply List.mem_eraseDups.mpr
  apply List.mem_append.mpr
  left
  apply List.mem_append.mpr
  left
  apply List.mem_flatMap.mpr
  refine ⟨a,List.mem_filter.mpr ⟨member,by simp [av,keep]⟩,?_⟩
  apply List.mem_map.mpr
  refine ⟨a.COLOURS,(mue_deduction_kept_word trace head p matched a member outside _).mpr rfl,?_⟩
  cases a; rfl

theorem mue_deduction_words_away {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (x : Vertex)
    (listed : x∈s.graph.NODES) (outside : ¬FreshSide u v x) (inputs : InputsAway s u v x) (w : ColourPath) :
    w∈(addresses s.graph x).map Seed.word ↔
      w∈(addresses (deductionGraph s.graph u v p) (location u v x)).map Seed.word := by
  have frame := trace_frame trace (initial_frame k)
  have kinds := mue_deduction_kinds trace head p matched
  have same := (DLDS.Flow.Fusion.matched_boundary _ _ _ _ matched).sameLevel
  have nonempty := mue_trace_nonempty_paths trace (initial_nonempty_paths k)
  have xv : x≠v := by intro eq; exact outside ⟨Or.inr eq,by simpa only [eq] using kinds.1⟩
  constructor
  · intro word
    obtain ⟨a,ha,endpoint,eq⟩ := (address_word_iff _ _ _).mp word
    exact (address_word_iff _ _ _).mpr ⟨_,mue_deduction_retained_record trace head p matched a ha
      (by simpa only [endpoint] using outside),by change location u v a.END=location u v x; rw [endpoint],eq⟩
  · intro word
    obtain ⟨b,hb,endpoint,eq⟩ := (address_word_iff _ _ _).mp word
    rcases mue_deduction_record_preimage trace head p matched b hb with ⟨a,ha,away,rfl⟩|⟨y,hy,e,he,ending⟩
    · have av : a.END≠v := by intro h; exact away ⟨Or.inr h,by simpa only [h] using kinds.1⟩
      have endEq := location_injective_without_right s.graph u v a.END x frame.numbers
        (realized_endpoint_listed frame nonempty a ha) listed av xv endpoint
      exact (address_word_iff _ _ _).mpr ⟨a,ha,endEq,eq⟩
    · have edge : e∈s.graph.EDGES ∧ e.END=y := by simpa [_root_.DLDS.Compression.MixedEliminationContraction.incoming] using he
      have lev := frame.levels e edge.1
      have yLevel : y.LEVEL=v.LEVEL := by rcases hy.1 with rfl|rfl <;> omega
      have ev : e.START≠v := by intro h; rw [h,edge.2] at lev; omega
      exact False.elim (inputs y hy e he
        (location_injective_without_right s.graph u v e.START x frame.numbers
          (frame.incidence.attached e edge.1).1 listed ev xv (ending.symm.trans endpoint)))

theorem mue_deduction_deep_no_record {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (y : Vertex) (fresh : FreshSide u v y)
    (x : Vertex) (inside : x∈properCone s y) (deep : y.LEVEL+1<x.LEVEL)
    (b : Ancestral) (member : b∈(deductionGraph s.graph u v p).PATHS) : b.END≠x := by
  intro endpoint
  have frame := trace_frame trace (initial_frame k)
  have same := (DLDS.Flow.Fusion.matched_boundary _ _ _ _ matched).sameLevel
  have yLevel : y.LEVEL=v.LEVEL := by rcases fresh.1 with rfl|rfl <;> omega
  rcases mue_deduction_record_preimage trace head p matched b member with ⟨a,ha,_,rfl⟩|⟨z,hz,e,he,ending⟩
  · exact proper_cone_no_record s y (mue_selected_fresh_cone trace head y fresh) x inside a ha
      (location_preimage_above u v x a.END same (by omega) endpoint)
  · have edge : e∈s.graph.EDGES ∧ e.END=z := by simpa [_root_.DLDS.Compression.MixedEliminationContraction.incoming] using he
    have lev := frame.levels e edge.1
    have zLevel : z.LEVEL=v.LEVEL := by rcases hz.1 with rfl|rfl <;> omega
    have eq := location_preimage_above u v x e.START same (by omega) (ending.symm.trans endpoint)
    rw [eq,edge.2] at lev
    omega

end DLDS.Compression.Ancestry.AncestrySchedule
