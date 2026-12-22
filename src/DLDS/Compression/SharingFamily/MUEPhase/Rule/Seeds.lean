import DLDS.Compression.SharingFamily.MUEPhase.Rule.Paths

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_deduction_side_member {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (x : Vertex) (fresh : FreshSide u v x)
    (a : Ancestral) (member : a∈side s.graph (location u v) (transportDeduction u v p) x .elimination) :
    a∈(deductionGraph s.graph u v p).PATHS := by
  have kinds := mue_deduction_kinds trace head p matched
  simp only [deductionGraph,records,List.mem_eraseDups,List.mem_append]
  rcases fresh with ⟨rfl|rfl,flag⟩
  · exact Or.inl (Or.inr (by simpa only [kinds.2.2,flag,↓reduceIte] using member))
  · exact Or.inr (by simpa only [kinds.2.1] using member)

theorem mue_deduction_incoming_zero {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (x : Vertex) (fresh : FreshSide u v x)
    (e : Deduction) (member : e∈_root_.DLDS.Compression.MixedEliminationContraction.incoming s.graph x) :
    (transportDeduction u v p e).COLOUR=0 := by
  have frame := trace_frame trace (initial_frame k)
  have same := (DLDS.Flow.Fusion.matched_boundary _ _ _ _ matched).sameLevel
  have recognized := mue_selected_fresh_elimination trace head x fresh.1 fresh.2
  have edge : e∈s.graph.EDGES ∧ e.END=x := by simpa [_root_.DLDS.Compression.MixedEliminationContraction.incoming] using member
  have level := frame.levels e edge.1
  have outside : ¬FreshSide u v e.START := by
    rintro ⟨hu|hu,_⟩ <;> rcases fresh.1 with hx|hx <;> rw [edge.2,hx] at level <;> rw [hu] at level <;> omega
  exact (mue_deduction_unchanged_colour trace head p matched e edge.1 outside).trans
    (DLDS.Compression.ContractionAlgebra.fresh_kind_incoming_zero s.graph x .elimination recognized e member)

theorem mue_deduction_fresh_seed {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (x : Vertex) (fresh : FreshSide u v x)
    (empty : _root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph x=[]) (e : Deduction)
    (input : e∈_root_.DLDS.Compression.MixedEliminationContraction.incoming s.graph x) :
    [0,deductionChannel u v p x]∈(addresses (deductionGraph s.graph u v p) (location u v e.START)).map Seed.word := by
  have frame := trace_frame trace (initial_frame k)
  have pair := DLDS.Flow.Fusion.matched_pair _ _ _ _ matched
  have same := (DLDS.Flow.Fusion.matched_boundary _ _ _ _ matched).sameLevel
  have pendingPair := pending_pair .mue s.graph u v (by rw [head]; simp)
  have hx : x∈s.graph.NODES := fresh.1.elim (fun h=>h ▸ pendingPair.1) (fun h=>h ▸ pendingPair.2.1)
  have positive : 0<x.LEVEL := by rcases fresh.1 with rfl|rfl <;> omega
  obtain ⟨out,ho,source⟩ := frame.shape.2.2 x hx positive
  have output : out∈_root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph x := List.mem_filter.mpr ⟨ho,by simpa using source⟩
  have zero := ((mue_trace_ports trace (initial_ports k) x hx fresh.2).1 out ho source).1
  have channel : (transportDeduction u v p out).COLOUR=deductionChannel u v p x := by
    simp only [transportDeduction,transportUse,deductionChannel,source,zero]
  have record := fresh_record s.graph (location u v) (transportDeduction u v p) x .elimination e out
    (by simp) empty input output
  rw [mue_deduction_incoming_zero trace head p matched x fresh e input,channel] at record
  exact (address_word_iff _ _ _).mpr ⟨_,mue_deduction_side_member trace head p matched x fresh _ record,rfl,rfl⟩

theorem mue_deduction_moved_seed {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (x : Vertex) (fresh : FreshSide u v x)
    (a : Ancestral) (arrival : a∈_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph x) (e : Deduction)
    (input : e∈_root_.DLDS.Compression.MixedEliminationContraction.incoming s.graph x) :
    (0::deductionChannel u v p x::a.COLOURS.tail)∈
      (addresses (deductionGraph s.graph u v p) (location u v e.START)).map Seed.word := by
  have prior : a∈s.graph.PATHS ∧ a.END=x := by simpa [_root_.DLDS.Compression.MixedEliminationContraction.arriving] using arrival
  obtain ⟨w,hw,record⟩ := moved_record s.graph (location u v) (transportDeduction u v p)
    x .elimination a e (by simp) arrival input
  rw [(mue_deduction_selected_word trace head p matched x fresh a prior.1 prior.2 w).mp hw,
    mue_deduction_incoming_zero trace head p matched x fresh e input] at record
  exact (address_word_iff _ _ _).mpr ⟨_,mue_deduction_side_member trace head p matched x fresh _ record,rfl,rfl⟩

end DLDS.Compression.Ancestry.AncestrySchedule
