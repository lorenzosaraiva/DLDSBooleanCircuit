import DLDS.Size.Cost.CombinedRoutesData
import DLDS.Size.Cost.CombinedRoutesLocal

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost DLDS.Size.VerifyCost DLDS.Flow.Certificate DLDS.Size.CheckerCost
namespace DLDS.Flow.Costed

theorem package_entry_bound (p : DLDS.Package) (v : Vertex) (K : Nat)
    (pk : DLDS.Encoding.BitCost.Cost.package p+1 ≤ K) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K)
    (e : Vertex × DLDS.Flow.ProductionRows.Production) (he : e ∈ p.productionList) :
    (entryRun false p v e).2 ≤ 16+64*K+authorizationBudget K+productionBudget K (lookupBudget K) := by
  have ec := member_cost DLDS.Encoding.BitCost.Cost.entry p.productionList e he
  have ev : DLDS.Encoding.BitCost.Cost.vertex e.1 ≤ K := by simp only [DLDS.Encoding.BitCost.Cost.entry] at ec; unfold DLDS.Encoding.BitCost.Cost.package DLDS.Encoding.BitCost.Cost.productionList at pk; omega
  have ep : DLDS.Encoding.BitCost.Cost.rule e.2 ≤ K := by simp only [DLDS.Encoding.BitCost.Cost.entry] at ec; unfold DLDS.Encoding.BitCost.Cost.package DLDS.Encoding.BitCost.Cost.productionList at pk; omega
  have dg : DLDS.Encoding.BitCost.Cost.graph p.certificate.graph ≤ K := by unfold DLDS.Encoding.BitCost.Cost.package DLDS.Encoding.BitCost.Cost.certificate at pk; omega
  have vc : (vertexRun e.1 v).2 ≤ 64*K := (vertex_bound _ _).trans (by omega)
  have ac := authorization_bound p.certificate.graph v e.2 K dg hv ep
  have pc := production_bound false (lookupRun p.certificate.rows) v e.2 K (lookupBudget K) hv ep
    (by intro u hu; apply package_lookup_bound p u.port K pk
        have us := (rule_input_size e.2 u hu).trans ep; unfold DLDS.Encoding.BitCost.Cost.use at us; omega)
    (by intro u _; rw [lookup_result]
        have rr := row_routes p.certificate.rows u.port
        unfold DLDS.Encoding.BitCost.Cost.package DLDS.Encoding.BitCost.Cost.certificate at pk; omega)
    (by intro u _ r hr; rw [lookup_result] at hr
        have rs := (member_cost DLDS.Encoding.BitCost.Cost.route (_root_.DLDS.Flow.Certificate.row p.certificate u.port) r hr).trans (package_stored_size p u.port)
        omega)
  dsimp only [entryRun]; split
  · split <;> dsimp only <;> omega
  · omega

theorem package_entry_length (p : DLDS.Package) (v : Vertex) (K : Nat)
    (pk : DLDS.Encoding.BitCost.Cost.package p+1 ≤ K) (e : Vertex × DLDS.Flow.ProductionRows.Production) (he : e ∈ p.productionList) :
    (entryRun false p v e).1.length ≤ (K+1)^3 := by
  have ec := member_cost DLDS.Encoding.BitCost.Cost.entry p.productionList e he
  have ep : DLDS.Encoding.BitCost.Cost.rule e.2 ≤ K := by simp only [DLDS.Encoding.BitCost.Cost.entry] at ec; unfold DLDS.Encoding.BitCost.Cost.package DLDS.Encoding.BitCost.Cost.productionList at pk; omega
  have hs := (DLDS.Size.VerifyCost.rule_seeds e.2).trans ep
  rw [entry_result]; split
  · unfold DLDS.Flow.ProductionRows.contribution; split
    · rw [← DLDS.Compression.Output.production_identity]
      apply (production_length (_root_.DLDS.Flow.Certificate.row p.certificate) v e.2 K (package_rows_length p K pk)).trans
      calc
        (K+1)^2*(e.2.seeds.length+1) ≤ (K+1)^2*(K+1) := by gcongr
        _ = (K+1)^3 := by ring
    · simp
  · simp

theorem raw_bound (p : DLDS.Package) (v : Vertex) (K : Nat)
    (pk : DLDS.Encoding.BitCost.Cost.package p+1 ≤ K) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) :
    (rawRun false p v).2 ≤ rawBudget K := by
  have n := list_count DLDS.Encoding.BitCost.Cost.entry entry_positive p.productionList
  have nt : p.productionList.length ≤ K := by unfold DLDS.Encoding.BitCost.Cost.package DLDS.Encoding.BitCost.Cost.productionList DLDS.Encoding.BitCost.Cost.list at pk; omega
  apply (flatMap_bound (entryRun false p v) p.productionList
    (16+64*K+authorizationBudget K+productionBudget K (lookupBudget K)) ((K+1)^3)
    (package_entry_bound p v K pk hv) (package_entry_length p v K pk)).trans
  unfold rawBudget; gcongr

theorem raw_count (p : DLDS.Package) (v : Vertex) (K : Nat)
    (pk : DLDS.Encoding.BitCost.Cost.package p+1 <= K) : (rawRun false p v).1.length <= rawCount K := by
  rw [rawRun,flatMap_result]
  have count := list_count DLDS.Encoding.BitCost.Cost.entry entry_positive p.productionList
  have len : p.productionList.length <= K+1 := by unfold DLDS.Encoding.BitCost.Cost.package DLDS.Encoding.BitCost.Cost.productionList DLDS.Encoding.BitCost.Cost.list at pk; omega
  apply (_root_.DLDS.Flow.ProductionRows.Export.flat_length_bound _ _ ((K+1)^3)
    (package_entry_length p v K pk)).trans
  calc
    _ <= (K+1)*((K+1)^3) := Nat.mul_le_mul_right _ len
    _ = rawCount K := by unfold rawCount; ring


theorem raw_payload (p : DLDS.Package) (v : Vertex) (K : Nat)
    (pk : DLDS.Encoding.BitCost.Cost.package p+1 ≤ K) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K)
    (r : _root_.DLDS.Flow.Routes.Route) (hr : r ∈ (rawRun false p v).1) : DLDS.Encoding.BitCost.Cost.route r ≤ 8*(K+1) := by
  rw [rawRun,flatMap_result] at hr
  obtain ⟨e,he,hr⟩ := List.mem_flatMap.mp hr
  rw [entry_result] at hr
  split at hr
  · unfold DLDS.Flow.ProductionRows.contribution at hr; split at hr
    · have ec := member_cost DLDS.Encoding.BitCost.Cost.entry p.productionList e he
      have ep : DLDS.Encoding.BitCost.Cost.rule e.2 ≤ K := by simp only [DLDS.Encoding.BitCost.Cost.entry] at ec; unfold DLDS.Encoding.BitCost.Cost.package DLDS.Encoding.BitCost.Cost.productionList at pk; omega
      rw [← DLDS.Compression.Output.production_identity] at hr
      exact production_payload (_root_.DLDS.Flow.Certificate.row p.certificate) v e.2 K hv ep (package_rows_payload p K pk) r hr
    · contradiction
  · contradiction

theorem raw_size (p : DLDS.Package) (v : Vertex) (K : Nat)
    (pk : DLDS.Encoding.BitCost.Cost.package p+1 ≤ K) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) :
    DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.route (rawRun false p v).1 ≤ payloadBudget K :=
  literal_uniform DLDS.Encoding.BitCost.Cost.route _ (rawCount K) (8*(K+1))
    (raw_count p v K pk) (raw_payload p v K pk hv)

theorem step_bound (p : DLDS.Package) (v : Vertex) (K : Nat)
    (pk : DLDS.Encoding.BitCost.Cost.package p+1 ≤ K) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) :
    (stepRun false p v).2 ≤ stepBudget K := by
  have rc := raw_bound p v K pk hv
  have rl := raw_count p v K pk
  have dc := dedup_bound routeRun (rawRun false p v).1 (1024*(K+1)) (by
    intro a ha b hb
    have sa := raw_payload p v K pk hv a ha
    have sb := raw_payload p v K pk hv b hb
    exact (route_bound a b).trans (by omega))
  have db : (dedupRun routeRun (rawRun false p v).1).2 ≤
      (rawCount K+1)^2*(1024*(K+1)+32) := dc.trans (by gcongr)
  dsimp only [stepRun]; unfold stepBudget; omega

theorem step_size (p : DLDS.Package) (v : Vertex) (K : Nat)
    (pk : DLDS.Encoding.BitCost.Cost.package p+1 ≤ K) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) :
    DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.route (stepRun false p v).1 ≤ payloadBudget K := by
  dsimp only [stepRun]
  rw [dedup_result routeRun route_beq]
  exact (literal_dedup _ _).trans (raw_size p v K pk hv)

theorem equation_bound (p : DLDS.Package) (v : Vertex) (K : Nat)
    (pk : DLDS.Encoding.BitCost.Cost.package p+1 ≤ K) (hv : DLDS.Encoding.BitCost.Cost.vertex v ≤ K) :
    (equationRun false p v).2 ≤ equationBudget K := by
  have lc := package_lookup_bound p v K pk hv
  have sc := step_bound p v K pk hv
  have ec := routes_bound (lookupRun p.certificate.rows v).1 (stepRun false p v).1
  have ss := step_size p v K pk hv
  have ls : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.route (lookupRun p.certificate.rows v).1 ≤ K := by
    rw [lookup_result]; exact (package_stored_size p v).trans pk
  dsimp only [equationRun]; unfold equationBudget; omega

theorem lines_bound (p : DLDS.Package) :
    (linesRun false p).2 ≤ localBudget (DLDS.Encoding.BitCost.Cost.package p) := by
  have n := graph_nodes_length p.graph
  have nk : p.graph.NODES.length ≤ DLDS.Encoding.BitCost.Cost.package p := by unfold DLDS.Encoding.BitCost.Cost.package; omega
  have h := all_bound (equationRun false p) p.graph.NODES (equationBudget (DLDS.Encoding.BitCost.Cost.package p+1)) (by
    intro v hv; apply equation_bound p v (DLDS.Encoding.BitCost.Cost.package p+1) (by omega)
    have vs := graph_node_size p.graph v hv
    unfold DLDS.Encoding.BitCost.Cost.package; omega)
  rw [Nat.add_comm 8 (equationBudget (DLDS.Encoding.BitCost.Cost.package p+1))] at h
  exact h.trans (by unfold localBudget; gcongr)

end DLDS.Flow.Costed
