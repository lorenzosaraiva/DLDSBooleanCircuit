import DLDS.NonHamiltonicity.RulesAlone.OuterLevels

/-!
A reachable graph retains the encoded root and its outer introductions. Every route there is
discharged, so acceptance of a generated proof is equivalent to a nonempty root row.
-/

open DLDS.Compression.CoherentQuotient

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.SharingFamily Compression.SharingFamily.Prefix
open Compression.Ancestry Compression.HorizontalCompressionInput Compression.CompressionInvariant
open Flow Flow.Routes Flow.ProductionRows Flow.ProductionFlow Flow.GridCertificateSoundness
open NonHamiltonicity NonHamiltonicity.Constructions.HamiltonianEncoding

def top (t : ProofTree) := (encodeNDTreeAt t 0 1).root

inductive Reach (t : ProofTree) : State → Prop where
  | start : Reach t (Compression.initial t)
  | move {ph : Phase} {s : State} {u v : Vertex} {a : Adaptive.Action s}
      (prior : Reach t s) (mem : (u,v) ∈ pending ph s.graph)
      (act : rulesStep ph s u v = .ok a) : Reach t a.next

theorem final_reached (t : ProofTree) :
    Reach t (ContractionScan.runWith rulesStep (Compression.initial t)).state :=
  ContractionScan.run_invariant (Reach t) rulesStep _ .start
    (fun _ _ _ _ _ mem act prior => .move prior mem act)

structure Frame (t : ProofTree) (k : Nat) (s : State) : Prop where
  incidence : ∃ f, EdgeMapProof.Cover (ndTreeToGraph t) s.graph f
  shape : RootShape (top t) s.graph
  retained : OuterSegment k (ndTreeToGraph t) s.graph
  walks : Realized s.graph

variable {t : ProofTree} {k : Nat} {s : State} {u v : Vertex} {ph : Phase}
  {a : Adaptive.Action s}

theorem top_zero (t : ProofTree) : (top t).LEVEL = 0 := encodeNDTreeAt_root_level ..

theorem initial_frame (t : ProofTree) (k : Nat) : Frame t k (Compression.initial t) := by
  refine ⟨⟨id,⟨⟨fun _ h => h,fun _ => rfl,fun _ => rfl,fun _ h => h⟩,
    fun e h => ⟨e,h,⟨rfl,rfl⟩,.inr rfl⟩,fun e h => ⟨e,h,rfl,rfl⟩⟩⟩,
    ⟨encodeNDTreeAt_root_mem_nodes ..,?_,?_⟩,⟨fun _ h _ => h,fun _ h _ => h⟩,
    fun _ h => (List.not_mem_nil h).elim⟩
  · exact fun x hx z => encoded_root_level_unique _ _ _ _ hx z
  · intro x hx pos
    rcases encodeNDTreeAt_node_root_or_starts_edge t 0 1 x hx with eq|e
    · rw [eq,encodeNDTreeAt_root_level] at pos; omega
    · exact e

theorem by_cover (wf : t.wellFormedB = true) (cl : t.dependencies = [])
    {g : Graph} {f : Vertex → Vertex} (c : EdgeMapProof.Cover (ndTreeToGraph t) g f) :
    WellFormed g := by
  apply c.formed (Flow.tree_valid t wf cl).1
  intro e he
  obtain ⟨v,p,hp,rest⟩ := tree_presented t e he
  exact ⟨v,p,treeProductions_subset_productions t wf hp,rest⟩

theorem Frame.formed (f : Frame t k s) (wf : t.wellFormedB = true) (cl : t.dependencies = []) :
    WellFormed s.graph := by
  obtain ⟨_,c⟩ := f.incidence
  exact by_cover wf cl c

theorem geometry {ctx : List Formula} {b : ProofTree}
    (src : t = closeOver ctx b) (wf : t.wellFormedB = true) (cl : t.dependencies = [])
    (mem : (u,v) ∈ pending ph s.graph) (act : rulesStep ph s u v = .ok a)
    (f : Frame t ctx.length s) : Frame t ctx.length a.next := by
  subst t
  obtain ⟨hu,hv,ne,lev,form⟩ := pending_pair _ _ _ _ mem
  have pair : EdgeMapProof.Pair s.graph u v := ⟨hu,ne,lev,form⟩
  have hi : ctx.length < u.LEVEL := by
    by_contra! h
    exact ne (unique_spine ctx b 0 1 u v (f.retained.node _ hu h)
      (f.retained.node _ hv (by omega)) lev (by omega))
  obtain ⟨j,c⟩ := f.incidence
  obtain ⟨m,step⟩ := EdgeMapProof.image pair act
  have composed := c.chain step
  have levels := domain_levels _ (by_cover wf cl composed)
  rcases origin pair act with scheduled | ⟨p,border,eq⟩
  · have shape := AncestrySchedule.action_shape _ _ _ _ _ _ f.shape (top_zero _) lev hu scheduled
    have paths := AncestrySchedule.action_paths _ _ _ _ _ lev
      (domain_levels _ (by_cover wf cl c)) f.walks scheduled
    exact ⟨⟨_,composed⟩,shape,f.retained.chain (schedule_low pair hi scheduled levels),paths.2⟩
  · rw [eq] at levels composed ⊢
    exact ⟨⟨_,composed⟩,deduction_shape _ _ _ _ _ f.shape (top_zero _) (by omega) lev,
      f.retained.chain ⟨(low_plan (p:=p) pair hi levels).node,(low_plan (p:=p) pair hi levels).edge⟩,plan_paths s pair border f.walks⟩

theorem frame_of_reach {ctx : List Formula} {b : ProofTree}
    (src : t = closeOver ctx b) (wf : t.wellFormedB = true) (cl : t.dependencies = [])
    (h : Reach t s) : Frame t ctx.length s := by
  induction h with
  | start => exact initial_frame ..
  | move _ mem act prior => exact geometry src wf cl mem act prior

theorem Frame.terminal (f : Frame t k s) {x : Vertex} (hx : x ∈ s.graph.NODES)
    (last : (Graph.neighborhood.outgoing x s.graph).isEmpty = true) : x = top t := by
  apply f.shape.2.1 _ hx
  by_contra! bad
  obtain ⟨e,he,src⟩ := f.shape.2.2 _ hx (by omega)
  rw [List.isEmpty_iff,outgoing_eq_filter,List.filter_eq_nil_iff] at last
  exact last _ he (decide_eq_true src)

theorem Frame.bounded (f : Frame t k s) (wf : t.wellFormedB = true) (cl : t.dependencies = []) :
    WordFrame (productions s.graph) := by
  intro v p hp
  exact selected_seed_fit (realized_fit (domain_levels _ (f.formed wf cl)) f.walks)
    ⟨hp,productions_authorized _ _ _ hp⟩

theorem Frame.discharged {ctx : List Formula} {b : ProofTree}
    (src : t = closeOver ctx b) (openBody : b.dependencies ≠ [])
    (f : Frame t ctx.length s) (wf : t.wellFormedB = true) (cl : t.dependencies = [])
    (fuel : Nat) (q : Route)
    (hit : q ∈ ProductionRows.evaluate (productions s.graph) s.graph fuel (top t)) :
    q.1 = [] ∧ q.2 = [] := by
  subst t
  have levels := domain_levels _ (f.formed wf cl)
  have outer : ctx ≠ [] := by intro h; subst ctx; exact openBody cl
  have guard : OuterEdges s.graph (closeOver ctx b) 0 1 ctx.length := by
    intro e he _ h
    exact f.retained.edge _ he (by have := levels _ he; omega)
  have sub := limited ctx b openBody outer s.graph 0 1 fuel guard q hit
  rw [cl,normalizeDep_nil] at sub
  exact ⟨List.eq_nil_iff_forall_not_mem.mpr (fun _ h => List.not_mem_nil (sub h)),
    level_zero_exhausts _ _ levels (f.bounded wf cl) _ (top_zero _) _ _ hit⟩

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.SharingFamily Compression.HorizontalCompressionInput
open Flow Flow.Routes Flow.ProductionRows Flow.FlowBranchingGridBridge
open NonHamiltonicity NonHamiltonicity.HamiltonianContext.Positional
open NonHamiltonicity.Constructions.HamiltonianEncoding

abbrev InputGraph := HamiltonianContext.Positional.Graph

def GeneratedFamily (t : ProofTree) : Prop :=
  ∃ (g : InputGraph) (inst : DecidableRel g.edge), ¬HasHamiltonianCycle g ∧
    (t = tree (@adjacency g inst) g.n ∨ t = schemaTree (@adjacency g inst) g.n ∨
      t = Covering.naiveTree (@adjacency g inst) g.n)

theorem generated_tree_properties {t : ProofTree} (fromGraph : GeneratedFamily t) :
    t.wellFormedB = true ∧ t.dependencies = [] ∧
    ∃ (ctx : List Formula) (b : ProofTree), t = closeOver ctx b ∧ b.dependencies ≠ [] := by
  obtain ⟨g,dec,noCycle,kind⟩ := fromGraph
  letI := dec
  have live := body_open (@adjacency g dec) g.n
  rcases kind with rfl|rfl|rfl
  · have z := graph_proof g noCycle
    exact ⟨z.1,z.2.1,_,_,rfl,live⟩
  · have z := schema_tree_proof g noCycle
    exact ⟨z.1,z.2.1,_,_,rfl,live⟩
  · have z := Covering.naive_checked g noCycle
    exact ⟨z.1,z.2.1,_,_,rfl,live⟩

def Live (t : ProofTree) (s : State) : Prop :=
  ProductionRows.evaluate (productions s.graph) s.graph (stdFuel s.graph) (top t) ≠ []

def ReachableLive (t : ProofTree) (s : State) : Prop := Reach t s ∧ Live t s

variable {t : ProofTree} {s : State}

theorem full_root (src : GeneratedFamily t) (r : Reach t s) (fuel : Nat) (q : Route)
    (hq : q ∈ ProductionRows.evaluate (productions s.graph) s.graph fuel (top t)) :
    q.1 = [] ∧ q.2 = [] := by
  obtain ⟨wf,cl,ctx,b,eq,nonempty⟩ := generated_tree_properties src
  exact Frame.discharged eq nonempty (frame_of_reach eq wf cl r) wf cl fuel q hq

theorem live_iff (src : GeneratedFamily t) (r : Reach t s) :
    accepted t s.graph = true ↔ Live t s := by
  obtain ⟨wf,cl,ctx,b,eq,nonempty⟩ := generated_tree_properties src
  have f := frame_of_reach eq wf cl r
  have formed := f.formed wf cl
  have last := EdgeMapProof.terminal formed (top_zero t)
  constructor
  · intro ok
    have passing := (validB_iff _).mp (Bool.and_eq_true_iff.mp ok).1
    exact ((Kernel.rootsB_iff ..).mp passing.2.2 _ f.shape.1 last).1
  · intro live
    refine Bool.and_eq_true_iff.mpr ⟨(validB_iff _).mpr
      ⟨formed,domain_levels _ formed,(Kernel.rootsB_iff ..).mpr ?_⟩,
      (Goal.hasRoot_iff ..).mpr ⟨top t,f.shape.1,last,encodeNDTreeAt_root_formula ..⟩⟩
    intro v hv term
    obtain rfl := f.terminal hv term
    exact ⟨live,full_root src r _⟩

theorem start_live (src : GeneratedFamily t) : ReachableLive t (Compression.initial t) := by
  obtain ⟨wf,cl,_⟩ := generated_tree_properties src
  exact ⟨.start,(live_iff src .start).mp
    (Bool.and_eq_true_iff.mpr ⟨(validB_iff _).mpr (Flow.tree_valid t wf cl),initial_goal t⟩)⟩

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open NonHamiltonicity NonHamiltonicity.GraphProof NonHamiltonicity.Constructions.HamiltonianEncoding
open NonHamiltonicity.HamiltonianContext.Positional Compression

def FinalRowNonempty (t : ProofTree) : Prop :=
  Live t (ContractionScan.runWith rulesStep (Compression.initial t)).state

theorem accepted_iff_final_row {t : ProofTree} (src : GeneratedFamily t) :
    accepted t (compressRules t) = true ↔ FinalRowNonempty t :=
  live_iff (s:=(ContractionScan.runWith rulesStep (Compression.initial t)).state) src (final_reached t)

end DLDS.NonHamiltonicity.RulesAlone
