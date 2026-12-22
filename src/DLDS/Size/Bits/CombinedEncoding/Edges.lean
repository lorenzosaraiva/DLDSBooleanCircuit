import DLDS.Size.Bits.CombinedEncoding.NodesBound

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.Ancestry.Uniform
open DLDS.Compression.SimpleFusion (Simple)
namespace DLDS.Flow.Size

theorem mde_simple {k : Nat} (s : State) (u v : Vertex) (l r : Deduction)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (ul : u∈s.graph.NODES) (vl : v∈s.graph.NODES)
    (sameLevel : u.LEVEL=v.LEVEL) (sameFormula : u.FORMULA=v.FORMULA)
    (pu : pureHyp s.graph u=true) (pv : pureHyp s.graph v=true)
    (sources : PureSources s.graph) (before : Simple s.graph) :
    Simple (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph := by
  have hypothesis := (pure_empty pu).1
  have fresh : DLDS.Compression.MixedEliminationContraction.replacement u v=DLDS.Compression.Contraction.replacement u v := by
    simp [DLDS.Compression.MixedEliminationContraction.replacement,DLDS.Compression.Contraction.replacement,hypothesis]
  have locations : mdeLoc u v=location u v := by
    funext x
    simp only [mdeLoc,location,DLDS.Compression.MixedEliminationContraction.replaceEndpoint,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,fresh]
  have mapping := mde_collapse s u v l r sameFormula
  rw [fresh,locations] at mapping
  apply collapse_simple mapping before frame.incidence.attached frame.levels frame.numbers ul sameLevel
  · intro e he f hf starts ends target
    exact pure_no_incoming pu e he ends
  · intro e he f hf source target ends
    have left := (sources u ul pu).1 e he source
    have right := (sources v vl pv).1 f hf target
    simp [DLDS.Compression.MixedEliminationContraction.rewriteDeduction,DLDS.Compression.MixedEliminationContraction.replaceEndpoint,source,target,ends,
      left.1,right.1,left.2,right.2,sameFormula]

theorem mde_action_simple {k : Nat} {s : State} {u v : Vertex} {rest : List (Vertex×Vertex)}
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (sources : PureSources s.graph) (before : Simple s.graph)
    (head : pending .mde s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action .mde s u v=some a) : Simple a.next.graph := by
  obtain ⟨l,r,model⟩ := DLDS.Compression.Ancestry.Existence.action_model s u v a chosen
  have pair := pending_pair .mde s.graph u v (by rw [head]; simp)
  rw [model.1]
  exact mde_simple s u v l r frame pair.1 pair.2.1 pair.2.2.2.1 pair.2.2.2.2
    model.2.1 model.2.2.1 sources before

theorem mde_trace_simple {k : Nat} {s z : State} (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mde s z)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (covered : InputCovered s.graph)
    (sources : PureSources s.graph) (before : Simple s.graph) : Simple z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih =>
    have child := DLDS.Compression.Ancestry.AncestrySchedule.action_sources frame covered sources head a chosen
    exact ih (DLDS.Compression.Ancestry.AncestrySchedule.action_frame frame head a chosen) child.1 child.2
      (mde_action_simple frame sources before head a chosen)

theorem hc_simple (k : Nat) : Simple (DLDS.Compression.Output.execute k).state.graph := by
  have first := (DLDS.Compression.Ancestry.AncestrySchedule.mue_output k).1
  have frame := DLDS.Compression.Ancestry.AncestrySchedule.trace_frame first (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k)
  have sources := DLDS.Compression.Ancestry.AncestrySchedule.trace_sources first (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k)
    (DLDS.Compression.Ancestry.AncestrySchedule.initial_sources k).1 (DLDS.Compression.Ancestry.AncestrySchedule.initial_sources k).2
  exact mde_trace_simple (DLDS.Compression.Output.execute_phases k).1 frame sources.1 sources.2
    (DLDS.Compression.Ancestry.AncestrySchedule.mue_simple first)

theorem hc_edges_nodup (k : Nat) : (DLDS.Compression.Output.execute k).state.graph.EDGES.Nodup := by
  have first := (DLDS.Compression.Ancestry.AncestrySchedule.mue_output k).1
  have frame := DLDS.Compression.Ancestry.AncestrySchedule.trace_frame first (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k)
  have middle := DLDS.Compression.Ancestry.AncestrySchedule.trace_selection first (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k)
    (DLDS.Compression.Ancestry.AncestrySchedule.initial_selection k).1 (DLDS.Compression.Ancestry.AncestrySchedule.initial_selection k).2
  exact (DLDS.Compression.Ancestry.AncestrySchedule.trace_selection (DLDS.Compression.Output.execute_phases k).1 frame middle.1 middle.2).2

theorem hc_edges_le_nodes_squared (k : Nat) :
    (DLDS.Compression.Output.execute k).state.graph.EDGES.length ≤
      (DLDS.Compression.Output.execute k).state.graph.NODES.length^2 := by
  have count := DLDS.Compression.SimpleFusion.edge_list_bound (DLDS.Compression.Output.execute k).state.graph
    (hc_simple k) (DLDS.Compression.Output.execute_frame k).incidence.attached (hc_edges_nodup k)
  exact count.trans (Nat.pow_le_pow_left (List.toFinset_card_le _) 2)

theorem hc_edges_polynomial (k : Nat) :
    (DLDS.Compression.Output.execute k).state.graph.EDGES.length ≤ ((3*k+2)*(4*k+2))^2 :=
  (hc_edges_le_nodes_squared k).trans (Nat.pow_le_pow_left (hc_nodes_polynomial k) 2)


end DLDS.Flow.Size
