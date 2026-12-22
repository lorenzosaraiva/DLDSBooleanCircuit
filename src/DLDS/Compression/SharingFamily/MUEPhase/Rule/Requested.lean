import DLDS.Compression.SharingFamily.MUEPhase.Rule.Cone
import DLDS.Compression.SharingFamily.Uniform.MDE.Routes

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Compression.SharingDependencyCoherence DLDS.Flow.AuthorizedDependencyCoherence
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

/-- Realize a requested real address at an immediate premise of the fresh
derived side. Its own inputs lie in the unchanged deep cone, so they are
constructed together with empty words before the requested reseed is used. -/
theorem mue_deduction_premise_word {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (rest : List (Vertex×Vertex)) (head : pending .mue s.graph=(u,v)::rest)
    (p : DLDS.Compression.Contraction.Plan) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (y : Vertex) (fresh : FreshSide u v y)
    (child : Frame k (deduction s u v p)) (e : Deduction) (edge : e∈_root_.DLDS.Compression.MixedEliminationContraction.incoming s.graph y)
    (w : ColourPath) (seed : w∈(addresses (deductionGraph s.graph u v p) (location u v e.START)).map Seed.word) :
    (Γ k e.START,w)∈DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
      (stdFuel (deduction s u v p).graph) (location u v e.START) := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have boundary := DLDS.Flow.Fusion.matched_boundary s.graph u v p matched
  have yLevel : y.LEVEL=v.LEVEL := by rcases fresh.1 with rfl|rfl <;> omega
  have clean := mue_selected_fresh_cone trace head y fresh
  have covered := (mue_trace_covered trace (initial_covered k).1 (initial_covered k).2).1
  have priorEdge : e∈s.graph.EDGES ∧ e.END=y := by simpa [_root_.DLDS.Compression.MixedEliminationContraction.incoming] using edge
  have listed := (frame.incidence.attached e priorEdge.1).1
  have level : e.START.LEVEL=y.LEVEL+1 := by simpa only [priorEdge.2] using frame.levels e priorEdge.1
  have inside : e.START∈properCone s y := List.mem_filter.mpr
    ⟨DLDS.Compression.Fan.pureCone_closed s y clean e priorEdge.1 (priorEdge.2 ▸ DLDS.Compression.Fan.cone_self _ _ _),decide_eq_true (by omega)⟩
  obtain ⟨q,selected⟩ := covered_selected frame covered e.START listed
  have computed := frame.coherent (e.START,q) selected.1
  have premise (input : Use Vertex) (hi : input∈q.inputs) :
      (Γ k input.port,[])∈DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
        (stdFuel s.graph) (transportUse u v p input).port ∧
      cross (transportUse u v p input) (Γ k input.port,[])=some [] ∧
      (transportUse u v p input).colour=0 := by
    have deep := deep_cone_input s y frame.levels clean e.START inside q selected input hi
    have facts := deep_cone_member deep
    have portListed := selected_input_listed s frame.incidence e.START q selected input hi
    have prior := mue_selected_cone_live trace head y fresh (stdFuel s.graph) input.port facts.1
      (by have bound:=countAbove_le s.graph input.port; unfold stdFuel; omega)
    have moved := mue_deduction_deep_routes trace head p matched y fresh _ input.port deep prior
    have unchanged := transport_use_above u v p input boundary.sameLevel (by omega)
    have fresh := mue_above_fresh trace u v member input.port portListed (by rw [boundary.sameLevel]; omega)
    have zero := ((mue_trace_ports trace (initial_ports k) input.port portListed fresh).1
      _ (selected_edge selected input hi) rfl).1
    refine ⟨by simpa only [unchanged] using moved,?_,by simpa only [unchanged] using zero⟩
    rw [unchanged]
    exact cross_assignment (mue_trace_labels trace (initial_labels k)) selected input hi zero
  have raw : (Γ k e.START,w)∈DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
      (stdFuel s.graph+1) (location u v e.START) := by
    apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
    have admitted : w∈DLDS.Flow.SeedFirstProduction.words true true [] (addresses (deductionGraph s.graph u v p) (location u v e.START)) :=
      (word_mem_iff _ _ _ _ _).mpr (Or.inr ⟨rfl,rfl,seed⟩)
    cases q with
    | hyp ss =>
      obtain ⟨chosen,hc,eq⟩ := List.mem_map.mp seed
      have result := DLDS.Flow.Local.hyp
        (prior:=DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph (stdFuel s.graph))
        (deduction_selected s u v e.START p matched _ selected) (List.mem_cons_of_mem .plain hc)
      change _root_.DLDS.Flow.normalizeDep [e.START.FORMULA]=Γ k e.START at computed
      simpa only [location_formula u v boundary.sameFormula,computed,eq] using result
    | intro a input ss =>
      have facts := premise input (by simp [Rule.inputs])
      have result := DLDS.Flow.Local.intro (deduction_selected s u v e.START p matched _ selected) facts.1 facts.2.1
        (by simpa only [transportProduction,facts.2.2,beq_self_eq_true] using admitted)
      change depRemove (Γ k input.port) a=Γ k e.START at computed
      simpa only [computed] using result
    | elim major minor ss =>
      have hm := premise major (by simp [Rule.inputs])
      have hn := premise minor (by simp [Rule.inputs])
      have result := DLDS.Flow.Local.elim (deduction_selected s u v e.START p matched _ selected) hm.1 hn.1 hm.2.1 hn.2.1
        (by simpa only [transportProduction,hm.2.2,hn.2.2,beq_self_eq_true,Bool.and_self] using admitted)
      change mergeDependencies (Γ k minor.port) (Γ k major.port)=Γ k e.START at computed
      simpa only [computed] using result
  have updatedListed : location u v e.START∈(deduction s u v p).graph.NODES :=
    DLDS.Compression.ContractionAlgebra.endpoint_member s.graph u v e.START p pair.1 pair.2.2.1 listed
  exact child.route_at_standard _ updatedListed _ _ raw

end DLDS.Compression.Ancestry.AncestrySchedule
