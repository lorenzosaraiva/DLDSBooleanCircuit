import DLDS.Compression.SharingFamily.MUEPhase.FreshWords
import DLDS.Compression.SharingFamily.MUEPhase.Rule.Common
import DLDS.Compression.SharingFamily.MUEPhase.Separate.Context

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

instance deductionSideDecidable (u v x : Vertex) : Decidable (FreshSide u v x) :=
  inferInstanceAs (Decidable ((x=u ∨ x=v) ∧ x.COLLAPSED=false))

def DeductionVariant (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) (x : Vertex) (prior updated : _root_.DLDS.Flow.Routes.Route) : Prop :=
  updated.1=prior.1 ∧ if FreshSide u v x then updated.2=deductionChannel u v p x::prior.2.tail else updated.2=prior.2

theorem deduction_variant_away {u v p x prior updated} (variant : DeductionVariant u v p x prior updated)
    (outside : ¬FreshSide u v x) : updated=prior := Prod.ext variant.1 (by simpa only [outside,ite_false] using variant.2)

theorem deduction_variant_nonempty {u v p x prior updated} (variant : DeductionVariant u v p x prior updated)
    (selected : FreshSide u v x) : updated.2.isEmpty=false := by
  have word : updated.2=deductionChannel u v p x::prior.2.tail := by simpa only [selected,ite_true] using variant.2
  simp [word]

theorem crossing_tail (input : Use Vertex) (r : _root_.DLDS.Flow.Routes.Route) (tail : ColourPath)
    (crossed : cross input r=some tail) : tail=r.2.tail := by
  unfold cross at crossed
  split at crossed
  · cases word : r.2 with
    | nil =>
      simp only [consume,word] at crossed
      split at crossed
      · simpa only [word,List.tail_nil] using (Option.some.inj crossed).symm
      · contradiction
    | cons c rest =>
      simp only [consume,word] at crossed
      split at crossed
      · simpa only [word,List.tail_cons] using (Option.some.inj crossed).symm
      · contradiction
  · contradiction

theorem cross_rechannel (prior next : Use Vertex) (r out : _root_.DLDS.Flow.Routes.Route) (tail : ColourPath)
    (deps : out.1=r.1) (word : out.2=next.colour::r.2.tail)
    (label : next.label=[] ∨ next.label=prior.label) (crossed : cross prior r=some tail) : cross next out=some tail := by
  have tailEq := crossing_tail prior r tail crossed
  have guard : (prior.label.isEmpty || depSetEq r.1 prior.label)=true := by
    unfold cross at crossed
    split at crossed
    · assumption
    · contradiction
  have updatedGuard : (next.label.isEmpty || depSetEq out.1 next.label)=true := by
    rcases label with wild|same
    · simp [wild]
    · simpa only [same,deps] using guard
  simp [cross,updatedGuard,word,consume,tailEq]

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_deduction_variant_cross {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (x : Vertex) (input : Use Vertex)
    (edge : input.edge id x∈s.graph.EDGES) (r out : _root_.DLDS.Flow.Routes.Route) (tail : ColourPath)
    (variant : DeductionVariant u v p input.port r out) (crossed : cross input r=some tail) :
    cross (transportUse u v p input) out=some tail := by
  have label : (transportUse u v p input).label=[] ∨ (transportUse u v p input).label=input.label := by
    simp only [transportUse]; split <;> simp_all
  by_cases selected : FreshSide u v input.port
  · have data : out.2=deductionChannel u v p input.port::r.2.tail := by simpa only [selected,ite_true] using variant.2
    have frame := trace_frame trace (initial_frame k)
    have zero : input.colour=0 := ((mue_trace_ports trace (initial_ports k) input.port
      (frame.incidence.attached _ edge).1 selected.2).1 _ edge rfl).1
    have colour : (transportUse u v p input).colour=deductionChannel u v p input.port := by
      rcases selected.1 with left|right
      · simp [deductionChannel,transportUse,left,zero]
      · simp [deductionChannel,transportUse,right,zero]
    exact cross_rechannel input _ r out tail variant.1 (by simpa only [colour] using data) label crossed
  · have eq := deduction_variant_away variant selected
    have colour := mue_deduction_unchanged_colour trace head p matched _ edge selected
    change (transportUse u v p input).colour=input.colour at colour
    rw [eq]
    exact cross_label_weaken input _ colour label r tail crossed

theorem mue_fresh_empty_cross_arrivals {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (x : Vertex) (side : FreshSide u v x)
    (fuel : Nat) (r : _root_.DLDS.Flow.Routes.Route) (prior : r∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel x)
    (input : Use Vertex) (crossed : cross input r=some []) : _root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph x=[] := by
  have words := mue_fresh_route_words trace head x side fuel r prior
  rcases (word_mem_iff _ _ _ _ _).mp words with ⟨empty,ordinary⟩|⟨_,_,seed⟩
  · have no : addresses s.graph x=[] := by simpa using ordinary
    simpa only [addresses,List.map_eq_nil_iff,_root_.DLDS.Compression.MixedEliminationContraction.arriving] using no
  · obtain ⟨a,ha,endpoint,word⟩ := (address_word_iff _ _ _).mp seed
    have long := mue_fresh_long trace a ha (by simpa only [endpoint] using side.2)
    have tail := crossing_tail input r [] crossed
    rw [word] at long
    cases h : r.2 with
    | nil => simp [h] at long
    | cons c rest =>
      have empty : rest=[] := by simpa only [h,List.tail_cons] using tail.symm
      simp [h,empty] at long

theorem mue_separate_fresh_empty_consumer {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (separate : p.edgeCase=false)
    (e : Deduction) (member : e∈s.graph.EDGES) (side : FreshSide u v e.START)
    (empty : _root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph e.START=[]) : _root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph e.END=[] := by
  rcases side.1 with left|right
  · have frame := trace_frame trace (initial_frame k)
    have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
    have endFresh := mue_left_empty_consumer_fresh trace head (by simpa only [left] using side.2)
      (by simpa only [left] using empty) e member left
    have listed := (frame.incidence.attached e member).2
    have template := mue_trace_templates trace (initial_templates k) (initial_selection k).2 _ listed endFresh
    have derived : e.END.HYPOTHESIS=false := by
      cases flag : e.END.HYPOTHESIS with
      | false => rfl
      | true =>
        have found := mem_incoming_of_mem_edges_end_eq e.END s.graph member rfl
        simpa [template.2 flag] using found
    apply mue_below_fresh_arrivals trace head _ listed endFresh derived
    have lev := frame.levels e member
    rw [left] at lev
    omega
  · have boundary := DLDS.Flow.Fusion.matched_boundary _ _ _ _ matched
    have output : e∈_root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph v := List.mem_filter.mpr ⟨member,by simpa using right⟩
    rw [boundary.outgoingRight] at output
    have eq := List.mem_singleton.mp output
    simpa only [eq] using mue_separate_empty_right_consumer trace head (by simpa only [right] using empty) p matched separate

theorem mue_separate_word_from_fresh {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (separate : p.edgeCase=false)
    (x : Vertex) (input : Use Vertex) (edge : input.edge id x∈s.graph.EDGES)
    (side : FreshSide u v input.port) (fuel : Nat) (r : _root_.DLDS.Flow.Routes.Route)
    (prior : r∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel input.port)
    (tail : ColourPath) (crossed : cross input r=some tail)
    (empty zero : Bool) (w : ColourPath)
    (word : w∈DLDS.Flow.SeedFirstProduction.words empty zero tail (addresses s.graph x)) : w=tail := by
  by_cases nil : tail=[]
  · have no := mue_fresh_empty_cross_arrivals trace head input.port side fuel r prior input (by simpa only [nil] using crossed)
    have consumer := mue_separate_fresh_empty_consumer trace head p matched separate _ edge side no
    have seeds : addresses s.graph x=[] := by
      change (_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph x).map _=[]
      rw [show _root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph x=[] from consumer]; rfl
    simpa only [seeds,DLDS.Flow.SeedFirstProduction.words_nil,List.mem_singleton] using word
  · rcases (word_mem_iff _ _ _ _ _).mp word with ordinary|seed
    · exact ordinary.1
    · exact False.elim (nil seed.2.1)

end DLDS.Compression.Ancestry.AncestrySchedule
