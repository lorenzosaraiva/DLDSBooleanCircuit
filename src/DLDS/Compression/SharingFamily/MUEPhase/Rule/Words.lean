import DLDS.Compression.SharingFamily.Uniform.NonemptyPaths
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.CommonWords

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.AuthorizedColourWalk
namespace DLDS.Compression.Ancestry.Uniform

def FreshSide (u v x : Vertex) : Prop := (x=u ∨ x=v) ∧ x.COLLAPSED=false

def deductionChannel (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) (x : Vertex) : Nat :=
  (transportUse u v p ⟨x,0,[]⟩).colour

theorem images_avoiding_literal (d : Graph) (change : Deduction→Deduction) (selected : Vertex→Prop)
    (colours : ∀e∈d.EDGES,¬ selected e.START → (change e).COLOUR=e.COLOUR)
    (x : Vertex) (word : ColourPath) (anchor : Vertex)
    (avoid : ∀y,selected y → ¬ DLDS.Compression.Fan.Chain d x y) (out : ColourPath)
    (member : out∈images d change x word anchor) : out=word := by
  induction word generalizing x out with
  | nil =>
    simp only [images] at member
    split at member
    · exact List.mem_singleton.mp member
    · contradiction
  | cons c rest ih =>
    simp only [images,List.mem_flatMap,List.mem_filter,List.mem_map] at member
    obtain ⟨e,⟨he,checks⟩,tail,ht,rfl⟩ := member
    have source : e.START=x := by simpa using (DLDS.Compression.SharingFamily.Preservation.and_true.mp checks).1
    have colour : e.COLOUR=c := by simpa using (DLDS.Compression.SharingFamily.Preservation.and_true.mp checks).2
    have outside : ¬selected e.START := by
      intro chosen
      apply avoid e.START chosen
      rw [←source]; exact .refl _
    have below : ∀y,selected y → ¬DLDS.Compression.Fan.Chain d e.END y := by
      intro y hy chain
      apply avoid y hy
      rw [←source]; exact .step e he chain
    rw [colours e he outside,colour,ih e.END below tail ht]

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_selected_fresh_cone {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (x : Vertex) (fresh : FreshSide u v x) :
    DLDS.Compression.Fan.pureConeB s x=true := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have listed : x∈s.graph.NODES := fresh.1.elim (fun h=>h ▸ pair.1) (fun h=>h ▸ pair.2.1)
  have level : x.LEVEL=u.LEVEL := by rcases fresh.1 with rfl|rfl <;> omega
  apply pure_cone_of_geometry s x listed frame.levels frame.incidence.attached
    (mue_trace_ports trace (initial_ports k)) (mue_trace_origins trace (initial_origins k)) fresh.2
  intro y hy above
  exact mue_above_fresh trace u v member y hy (by omega)

theorem mue_deduction_unchanged_colour {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (e : Deduction)
    (member : e∈s.graph.EDGES) (outside : ¬FreshSide u v e.START) :
    (transportDeduction u v p e).COLOUR=e.COLOUR := by
  have boundary := DLDS.Flow.Fusion.matched_boundary _ _ _ _ matched
  have raw : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES :=
    (List.mem_filter.mp (List.mem_mergeSort.mp (show (u,v)∈pending .mue s.graph by rw [head]; simp))).1
  have rightFresh := (trace_selection trace (initial_frame k) (initial_selection k).1 (initial_selection k).2).1 u v raw
  by_cases left : e.START=u
  · have collapsed : u.COLLAPSED=true := by
      cases flag : u.COLLAPSED with
      | true => rfl
      | false => exact False.elim (outside ⟨Or.inl left,by simpa only [left] using flag⟩)
    by_cases common : p.edgeCase=true
    · exact mue_common_colours trace head collapsed p matched common e member
    · have no := Bool.eq_false_iff.mpr common
      have kind : p.leftKind=.extended := by simpa only [collapsed,↓reduceIte] using boundary.leftKind
      simp [transportDeduction,transportUse,left,no,kind]
  · have right : e.START≠v := by
      intro eq
      exact outside ⟨Or.inr eq,by simpa only [eq] using rightFresh⟩
    simp [transportDeduction,transportUse,left,right]

theorem mue_deduction_kept_word {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (a : Ancestral) (member : a∈s.graph.PATHS) (outside : ¬FreshSide u v a.END) (word : ColourPath) :
    word∈words s.graph (transportDeduction u v p) a ↔ word=a.COLOURS := by
  have avoid : ∀y,FreshSide u v y → ¬DLDS.Compression.Fan.Chain s.graph a.END y := by
    intro y hy chain
    have same := DLDS.Compression.Fan.no_transit_ancestry s y (mue_selected_fresh_cone trace head y hy) a member chain
    exact outside (same ▸ hy)
  have literal (w : ColourPath) (hw : w∈words s.graph (transportDeduction u v p) a) : w=a.COLOURS := by
    simp only [words] at hw
    split at hw
    · exact List.mem_singleton.mp hw
    · exact images_avoiding_literal s.graph _ (FreshSide u v)
        (mue_deduction_unchanged_colour trace head p matched) a.END a.COLOURS a.START avoid w hw
  constructor
  · exact literal word
  · intro eq
    obtain ⟨w,hw⟩ := List.exists_mem_of_ne_nil _ (words_nonempty s.graph (transportDeduction u v p) a)
    rw [eq,←literal w hw]; exact hw

theorem mue_deduction_selected_word {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (x : Vertex) (fresh : FreshSide u v x) (a : Ancestral)
    (member : a∈s.graph.PATHS) (endpoint : a.END=x) (word : ColourPath) :
    word∈words s.graph (transportDeduction u v p) a ↔ word=deductionChannel u v p x::a.COLOURS.tail := by
  have frame := trace_frame trace (initial_frame k)
  have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
  have listed : x∈s.graph.NODES := fresh.1.elim (fun h=>h ▸ pair.1) (fun h=>h ▸ pair.2.1)
  have level : x.LEVEL=u.LEVEL := by rcases fresh.1 with rfl|rfl <;> omega
  have nonempty := mue_trace_nonempty_paths trace (initial_nonempty_paths k) a member
  have literal (w : ColourPath) (hw : w∈words s.graph (transportDeduction u v p) a) :
      w=deductionChannel u v p x::a.COLOURS.tail := by
    rw [words_eq (frame.realized a member)] at hw
    cases address : a.COLOURS with
    | nil => exact False.elim (nonempty address)
    | cons c tail =>
      simp only [endpoint,address,images,List.mem_flatMap,List.mem_filter,List.mem_map] at hw
      obtain ⟨e,⟨he,checks⟩,out,ho,rfl⟩ := hw
      have source : e.START=x := by simpa using (DLDS.Compression.SharingFamily.Preservation.and_true.mp checks).1
      have zero := ((mue_trace_ports trace (initial_ports k) x listed fresh.2).1 e he source).1
      have edgeLevel := frame.levels e he
      have avoid : ∀y,FreshSide u v y → ¬DLDS.Compression.Fan.Chain s.graph e.END y := by
        intro y hy chain
        have bound := DLDS.Compression.Ancestry.chain_levels frame.levels chain
        have same : y.LEVEL=x.LEVEL := by rcases hy.1 with rfl|rfl <;> omega
        rw [source] at edgeLevel
        omega
      have tailEq := images_avoiding_literal s.graph _ (FreshSide u v)
        (mue_deduction_unchanged_colour trace head p matched) e.END tail a.START avoid out ho
      have channel : (transportDeduction u v p e).COLOUR=deductionChannel u v p x := by
        simp only [transportDeduction,transportUse,deductionChannel,source,zero]
      simp only [channel,tailEq,address,List.tail_cons]
  constructor
  · exact literal word
  · intro eq
    obtain ⟨w,hw⟩ := List.exists_mem_of_ne_nil _ (words_nonempty s.graph (transportDeduction u v p) a)
    rw [eq,←literal w hw]; exact hw

end DLDS.Compression.Ancestry.AncestrySchedule
