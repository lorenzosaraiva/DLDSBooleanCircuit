import DLDS.Compression.SharingFamily.MUEPhase.Rule.Fresh
import DLDS.Compression.SharingFamily.Uniform.Zero.Fan

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_common_all_colours {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (common : p.edgeCase=true) :
    ∀e∈s.graph.EDGES,(transportDeduction u v p e).COLOUR=e.COLOUR := by
  have frame := trace_frame trace (initial_frame k)
  intro e he
  by_cases fresh : FreshSide u v e.START
  · have zero := ((mue_trace_ports trace (initial_ports k) e.START
      (frame.incidence.attached e he).1 fresh.2).1 e he rfl).1
    rcases fresh.1 with h|h <;> simp [transportDeduction,transportUse,common,h,zero]
  · exact mue_deduction_unchanged_colour trace head p matched e he fresh

theorem mue_fresh_route_words {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (x : Vertex) (fresh : FreshSide u v x)
    (fuel : Nat) (r : _root_.DLDS.Flow.Routes.Route) (prior : r∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel x) :
    r.2∈DLDS.Flow.SeedFirstProduction.words true true [] (addresses s.graph x) := by
  have frame := trace_frame trace (initial_frame k)
  have recognized := mue_selected_fresh_elimination trace head x fresh.1 fresh.2
  have clean := mue_selected_fresh_cone trace head x fresh
  have seeds := trace_addresses trace (initial_addresses k)
  have inputFacts (q : Production) (selected : Selected s.productionList s.graph x q)
      (input : Use Vertex) (hi : input∈q.inputs) : input.colour=0 ∧
      ∀n r,r∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph n input.port → r.2=[] := by
    have edge : input.edge id x∈_root_.DLDS.Compression.MixedEliminationContraction.incoming s.graph x :=
      List.mem_filter.mpr ⟨selected_edge selected input hi,by simp [Use.edge]⟩
    refine ⟨DLDS.Compression.ContractionAlgebra.fresh_kind_incoming_zero s.graph x .elimination recognized _ edge,?_⟩
    have inside := proper_cone_input s x frame.levels clean x (DLDS.Compression.Fan.cone_self _ _ _) (Nat.le_refl _) q selected input hi
    exact fun n r hr=>proper_cone_words_empty s x frame.levels clean n input.port inside r hr
  cases fuel with
  | zero => contradiction
  | succ fuel =>
    cases (DLDS.Flow.local_iff _ _ _ _ _).mp prior with
    | hyp selected hs =>
      have hyp : x.HYPOTHESIS=true := (DLDS.Compression.SharingFamily.Preservation.and_true.mp (DLDS.Compression.SharingFamily.Preservation.and_true.mp selected.2).1).1
      simp [mue_selected_fresh_not_hyp trace head x fresh.1 fresh.2] at hyp
    | intro selected input crossed word =>
      rename_i a inputUse ss r tail w
      have facts := inputFacts _ selected inputUse (by simp [Rule.inputs])
      have empty := facts.2 fuel r input
      have tailEq := DLDS.Compression.Fan.empty_cross_tail _ _ _ empty crossed
      have seedEq : ss=addresses s.graph x := seeds _ selected.1
      simpa only [empty,List.isEmpty_nil,facts.1,beq_self_eq_true,tailEq,seedEq] using word
    | elim selected major minor cm cn word =>
      rename_i m n ss rm rn tail w
      have fm := inputFacts _ selected m (by simp [Rule.inputs])
      have fn := inputFacts _ selected n (by simp [Rule.inputs])
      have em := fm.2 fuel rm major
      have en := fn.2 fuel rn minor
      have tailEq := DLDS.Compression.Fan.empty_cross_tail _ _ _ em cm
      have seedEq : ss=addresses s.graph x := seeds _ selected.1
      simpa only [em,en,List.isEmpty_nil,fm.1,fn.1,beq_self_eq_true,Bool.and_self,tailEq,seedEq] using word

theorem mue_common_fresh_variant {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (common : p.edgeCase=true)
    (x : Vertex) (fresh : FreshSide u v x) (child : Frame k (deduction s u v p))
    (fuel : Nat) (r : _root_.DLDS.Flow.Routes.Route) (prior : r∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel x) :
    ∃out∈DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
      (stdFuel (deduction s u v p).graph) (location u v x),ZeroVariant (FreshSide u v x) r out := by
  have route := mue_deduction_fresh_route trace head p matched x fresh child fuel r prior
  have zero : deductionChannel u v p x=0 := by
    rcases fresh.1 with h|h <;> simp [deductionChannel,transportUse,common,h]
  rw [zero] at route
  refine ⟨(r.1,0::r.2.tail),route,rfl,?_⟩
  have words := mue_fresh_route_words trace head x fresh fuel r prior
  rcases (word_mem_iff _ _ _ _ _).mp words with ⟨empty,_⟩|⟨_,_,seed⟩
  · exact Or.inr ⟨fresh,empty,by simp [empty]⟩
  · obtain ⟨a,ha,endpoint,wordEq⟩ := (address_word_iff _ _ _).mp seed
    have frame := trace_frame trace (initial_frame k)
    have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
    have listed : x∈s.graph.NODES := fresh.1.elim (fun h=>h ▸ pair.1) (fun h=>h ▸ pair.2.1)
    have headZero := fresh_arrival_zero s frame.realized (mue_trace_nonempty_paths trace (initial_nonempty_paths k))
      (mue_trace_ports trace (initial_ports k)) x listed fresh.2 a (List.mem_filter.mpr ⟨ha,by simpa using endpoint⟩)
    exact Or.inl (head_zero_cons r.2 (wordEq ▸ headZero))

theorem mue_inputs_away {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (x : Vertex) (away : ¬FreshSide u v x)
    (q : Production) (selected : Selected s.productionList s.graph x q) (input : Use Vertex) (hi : input∈q.inputs) :
    InputsAway s u v input.port := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have frame := trace_frame trace (initial_frame k)
  have pair := pending_pair .mue s.graph u v member
  have portListed := selected_input_listed s frame.incidence x q selected input hi
  intro y hy e he source
  have edge : e∈s.graph.EDGES ∧ e.END=y := by simpa [_root_.DLDS.Compression.MixedEliminationContraction.incoming] using he
  have level := frame.levels e edge.1
  have yLevel : y.LEVEL=u.LEVEL := by rcases hy.1 with rfl|rfl <;> omega
  have fresh := mue_above_fresh trace u v member input.port portListed (by rw [source,edge.2] at level; omega)
  have eq := (mue_trace_ports trace (initial_ports k) input.port portListed fresh).2
    (input.edge id x) (selected_edge selected input hi) e edge.1 rfl source
  have xy : x=y := by simpa only [Use.edge,edge.2] using congrArg Deduction.END eq
  exact away (xy ▸ hy)

end DLDS.Compression.Ancestry.AncestrySchedule
