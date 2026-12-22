import DLDS.Compression.SharingFamily.MUEPhase.Rule.Requested
import DLDS.Compression.SharingFamily.MUEPhase.Rule.Seeds

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Compression.SharingDependencyCoherence DLDS.Flow.AuthorizedDependencyCoherence
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_deduction_fresh_requested {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (rest : List (Vertex×Vertex)) (head : pending .mue s.graph=(u,v)::rest)
    (p : DLDS.Compression.Contraction.Plan) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (x : Vertex) (fresh : FreshSide u v x)
    (child : Frame k (deduction s u v p)) (q : Production) (selected : Selected s.productionList s.graph x q)
    (hasInput : q.inputs≠[]) (tail : ColourPath)
    (permissions : ∀input∈q.inputs,(0::tail)∈(addresses (deductionGraph s.graph u v p) (location u v input.port)).map Seed.word) :
    (Γ k x,tail)∈DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
      (stdFuel (deduction s u v p).graph) (location u v x) := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have boundary := DLDS.Flow.Fusion.matched_boundary s.graph u v p matched
  have xLevel : x.LEVEL=v.LEVEL := by rcases fresh.1 with rfl|rfl <;> omega
  have priorListed : x∈s.graph.NODES := fresh.1.elim (fun h=>h ▸ pair.1) (fun h=>h ▸ pair.2.1)
  have recognized := mue_selected_fresh_elimination trace head x fresh.1 fresh.2
  have computed := frame.coherent (x,q) selected.1
  have premise (input : Use Vertex) (hi : input∈q.inputs) :
      (Γ k input.port,0::tail)∈DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
        (stdFuel (deduction s u v p).graph) (transportUse u v p input).port ∧
      cross (transportUse u v p input) (Γ k input.port,0::tail)=some tail := by
    have edge : input.edge id x∈_root_.DLDS.Compression.MixedEliminationContraction.incoming s.graph x :=
      List.mem_filter.mpr ⟨selected_edge selected input hi,by simp [Use.edge]⟩
    have route := mue_deduction_premise_word trace u v rest head p matched x fresh child
      (input.edge id x) edge (0::tail) (permissions input hi)
    have zero : input.colour=0 := DLDS.Compression.ContractionAlgebra.fresh_kind_incoming_zero s.graph x .elimination recognized _ edge
    have lev := DLDS.Flow.selected_use_level frame.levels selected input hi
    have unchanged := transport_use_above u v p input boundary.sameLevel (by omega)
    have label := mue_trace_labels trace (initial_labels k) _ (selected_edge selected input hi)
    change input.label=[] ∨ input.label=Γ k input.port at label
    refine ⟨route,?_⟩
    rw [unchanged]
    rcases label with label|label <;> simp [cross,zero,label,consume,depSetEq_self]
  have raw : (Γ k x,tail)∈DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
      (stdFuel (deduction s u v p).graph+1) (location u v x) := by
    apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
    cases q with
    | hyp ss => exact False.elim (hasInput rfl)
    | intro a input ss =>
      have h := premise input (by simp [Rule.inputs])
      have result := DLDS.Flow.Local.intro (deduction_selected s u v x p matched _ selected) h.1 h.2
        (ordinary_nonempty_input _ tail _)
      change depRemove (Γ k input.port) a=Γ k x at computed
      simpa only [computed] using result
    | elim major minor ss =>
      have hm := premise major (by simp [Rule.inputs])
      have hn := premise minor (by simp [Rule.inputs])
      have result := DLDS.Flow.Local.elim (deduction_selected s u v x p matched _ selected) hm.1 hn.1 hm.2 hn.2
        (ordinary_nonempty_input _ tail _)
      change mergeDependencies (Γ k minor.port) (Γ k major.port)=Γ k x at computed
      simpa only [computed] using result
  have listed : location u v x∈(deduction s u v p).graph.NODES :=
    DLDS.Compression.ContractionAlgebra.endpoint_member s.graph u v x p pair.1 pair.2.2.1 priorListed
  exact child.route_at_standard _ listed _ _ raw

theorem mue_deduction_fresh_route {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (x : Vertex) (fresh : FreshSide u v x)
    (child : Frame k (deduction s u v p)) (fuel : Nat) (r : _root_.DLDS.Flow.Routes.Route)
    (prior : r∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel x) :
    (r.1,deductionChannel u v p x::r.2.tail)∈
      DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
        (stdFuel (deduction s u v p).graph) (location u v x) := by
  have frame := trace_frame trace (initial_frame k)
  have recognized := mue_selected_fresh_elimination trace head x fresh.1 fresh.2
  have clean := mue_selected_fresh_cone trace head x fresh
  have seeds := trace_addresses trace (initial_addresses k)
  have deps := evaluate_dependencies (enabled_of_productionList frame.coherent) fuel x r
    (DLDS.Flow.SeedFirstProduction.evaluate_subset _ _ fuel x prior)
  have inputFacts (q : Production) (selected : Selected s.productionList s.graph x q)
      (input : Use Vertex) (hi : input∈q.inputs) : input.colour=0 ∧
      ∀n r,r∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph n input.port → r.2=[] := by
    have edge : input.edge id x∈_root_.DLDS.Compression.MixedEliminationContraction.incoming s.graph x :=
      List.mem_filter.mpr ⟨selected_edge selected input hi,by simp [Use.edge]⟩
    refine ⟨DLDS.Compression.ContractionAlgebra.fresh_kind_incoming_zero s.graph x .elimination recognized _ edge,?_⟩
    have inside := proper_cone_input s x frame.levels clean x (DLDS.Compression.Fan.cone_self _ _ _) (Nat.le_refl _) q selected input hi
    exact fun n r hr=>proper_cone_words_empty s x frame.levels clean n input.port inside r hr
  have deliver (q : Production) (selected : Selected s.productionList s.graph x q) (hasInput : q.inputs≠[])
      (w : ColourPath) (word : w∈DLDS.Flow.SeedFirstProduction.words true true [] (addresses s.graph x)) :
      (Γ k x,deductionChannel u v p x::w.tail)∈
        DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph
          (stdFuel (deduction s u v p).graph) (location u v x) := by
    apply mue_deduction_fresh_requested trace u v rest head p matched x fresh child q selected hasInput
    intro input hi
    have edge : input.edge id x∈_root_.DLDS.Compression.MixedEliminationContraction.incoming s.graph x :=
      List.mem_filter.mpr ⟨selected_edge selected input hi,by simp [Use.edge]⟩
    rcases (word_mem_iff _ _ _ _ _).mp word with ⟨empty,ordinary⟩|⟨_,_,seed⟩
    · have addressesEmpty : addresses s.graph x=[] := by simpa using ordinary
      have arrivalsEmpty : _root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph x=[] := by
        simpa only [addresses,List.map_eq_nil_iff,_root_.DLDS.Compression.MixedEliminationContraction.arriving] using addressesEmpty
      simpa only [empty,List.tail_nil] using
        mue_deduction_fresh_seed trace head p matched x fresh arrivalsEmpty _ edge
    · obtain ⟨a,ha,endpoint,wordEq⟩ := (address_word_iff _ _ _).mp seed
      have arrival : a∈_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph x := List.mem_filter.mpr ⟨ha,by simpa using endpoint⟩
      simpa only [wordEq] using mue_deduction_moved_seed trace head p matched x fresh a arrival _ edge
  cases fuel with
  | zero => contradiction
  | succ fuel =>
    cases (DLDS.Flow.local_iff _ _ _ _ _).mp prior with
    | hyp selected hs =>
      have hyp : x.HYPOTHESIS=true := (DLDS.Compression.SharingFamily.Preservation.and_true.mp (DLDS.Compression.SharingFamily.Preservation.and_true.mp selected.2).1).1
      have no := mue_selected_fresh_not_hyp trace head x fresh.1 fresh.2
      simp [no] at hyp
    | intro selected input crossed word =>
      rename_i a inputUse ss r tail w
      have facts := inputFacts _ selected inputUse (by simp [Rule.inputs])
      have empty := facts.2 fuel r input
      have tailEq := DLDS.Compression.Fan.empty_cross_tail _ _ _ empty crossed
      have seedEq : ss=addresses s.graph x := seeds _ selected.1
      have admitted : w∈DLDS.Flow.SeedFirstProduction.words true true [] (addresses s.graph x) := by
        simpa only [empty,List.isEmpty_nil,facts.1,beq_self_eq_true,tailEq,seedEq] using word
      change depRemove r.1 a=Γ k x at deps
      rw [deps]
      exact deliver _ selected (by simp [Rule.inputs]) w admitted
    | elim selected major minor cm cn word =>
      rename_i m n ss rm rn tail w
      have fm := inputFacts _ selected m (by simp [Rule.inputs])
      have fn := inputFacts _ selected n (by simp [Rule.inputs])
      have em := fm.2 fuel rm major
      have en := fn.2 fuel rn minor
      have tailEq := DLDS.Compression.Fan.empty_cross_tail _ _ _ em cm
      have seedEq : ss=addresses s.graph x := seeds _ selected.1
      have admitted : w∈DLDS.Flow.SeedFirstProduction.words true true [] (addresses s.graph x) := by
        simpa only [em,en,List.isEmpty_nil,fm.1,fn.1,beq_self_eq_true,Bool.and_self,tailEq,seedEq] using word
      change mergeDependencies rn.1 rm.1=Γ k x at deps
      rw [deps]
      exact deliver _ selected (by simp [Rule.inputs]) w admitted

end DLDS.Compression.Ancestry.AncestrySchedule
