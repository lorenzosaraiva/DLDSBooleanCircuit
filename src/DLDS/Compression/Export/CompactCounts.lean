import DLDS.Compression.Export.CompactProducer
import DLDS.Size.Bits.CombinedEncoding.Edges
import DLDS.Size.Bits.CombinedEncoding.Words
import DLDS.Size.Bits.ProductionEncoding.RouteBounds

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.Compact
open DLDS.Flow.ProductionRows.Export DLDS.Size.AuthorizedRouteBounds

theorem nodes (k : Nat) : (package k).graph.NODES.length ≤ (3*k+2)*(4*k+2) := by
  simpa only [package,packageOf,stateOf,graphOf,records,DLDS.Flow.PastErasure.graph,List.length_map] using
    DLDS.Flow.Size.hc_nodes_polynomial k

theorem edges (k : Nat) : (package k).graph.EDGES.length ≤ ((3*k+2)*(4*k+2))^2 := by
  simpa only [package,packageOf,stateOf,graphOf,records,DLDS.Flow.PastErasure.graph,List.length_map] using
    DLDS.Flow.Size.hc_edges_polynomial k

theorem past_empty (k : Nat) (v : Vertex) (hv : v ∈ (package k).graph.NODES) : v.PAST = [] := by
  obtain ⟨x,_,rfl⟩ := List.mem_map.mp hv
  rfl


theorem paths_length (k : Nat) :
    (package k).graph.PATHS.length ≤ (DLDS.Compression.Output.package k).graph.PATHS.length := by
  rw [DLDS.Compression.Output.package_identity]
  exact (DLDS.Search.Circuit.eraseDups_length_le _).trans_eq (List.length_map _)

theorem path_words (k : Nat) (a : Ancestral) (ha : a ∈ (package k).graph.PATHS) :
    a.COLOURS.length ≤ 3*k+1 := by
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp ha)
  exact DLDS.Flow.Size.hc_path_word_bound k prior ho

theorem word_total (k : Nat) :
    DLDS.Flow.FlowSize.wordTotal (package k).graph ≤ (package k).graph.PATHS.length*(3*k+1) :=
  DLDS.Search.Circuit.sum_map_bound _ _ _ (path_words k)


theorem productionList_entries (k : Nat) :
    (package k).productionList.length ≤
      ((3*k+2)*(4*k+2))*(1+((3*k+2)*(4*k+2))^2+((3*k+2)*(4*k+2))^4)*
        ((package k).graph.PATHS.length+2) := by
  have bound := canonical_polynomial_entries (graphOf (DLDS.Compression.Output.execute k).state.graph)
    (exactProductions (DLDS.Compression.Output.execute k).state.productionList)
  change (package k).productionList.length ≤
    (package k).graph.NODES.length*(1+(package k).graph.EDGES.length+(package k).graph.EDGES.length^2)*
      ((package k).graph.PATHS.length+2) at bound
  apply bound.trans
  have hn := nodes k
  have he := edges k
  calc
    _ ≤ ((3*k+2)*(4*k+2))*(1+((3*k+2)*(4*k+2))^2+(((3*k+2)*(4*k+2))^2)^2)*
        ((package k).graph.PATHS.length+2) := by gcongr
    _ = _ := by ring

theorem productionList_slots (k : Nat) (e) (he : e ∈ (package k).productionList) :
    e.2.inputs.length ≤ 2 ∧ e.2.seeds.length ≤ 1 := canonical_slots _ _ e he

theorem dependencies (k fuel : Nat) (v : Vertex) (hv : v ∈ (package k).graph.NODES)
    (r : _root_.DLDS.Flow.Routes.Route) (hr : r ∈ DLDS.Flow.ProductionRows.evaluate (package k).productionList (package k).graph fuel v) :
    r.1 = DLDS.Compression.SharingDependencyCoherence.Γ k v := by
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp hv
  exact DLDS.Flow.AuthorizedDependencyCoherence.evaluate_dependencies
    (DLDS.Flow.AuthorizedDependencyCoherence.enabled_of_productionList (DLDS.Compression.Output.execute_frame k).coherent)
    fuel prior r ((hc_routes k fuel prior ho r).mp hr)

theorem fibre_one (k fuel : Nat) (v : Vertex) (hv : v ∈ (package k).graph.NODES) (word : ColourPath) :
    (fibre (package k).productionList (package k).graph fuel v word).card ≤ 1 := by
  apply Finset.card_le_one.mpr
  intro a ha b hb
  obtain ⟨ha,wa⟩ := Finset.mem_filter.mp ha
  obtain ⟨hb,wb⟩ := Finset.mem_filter.mp hb
  exact Prod.ext ((dependencies k fuel v hv a (List.mem_toFinset.mp ha)).trans
    (dependencies k fuel v hv b (List.mem_toFinset.mp hb)).symm) (wa.trans wb.symm)

theorem kappa_one (k fuel : Nat) (v : Vertex) (hv : v ∈ (package k).graph.NODES) :
    kappa (package k).productionList (package k).graph fuel v ≤ 1 := by
  apply Finset.sup_le
  intro word _
  exact fibre_one k fuel v hv word

theorem row_length (k fuel : Nat) (v : Vertex) (hv : v ∈ (package k).graph.NODES) :
    (DLDS.Flow.ProductionRows.evaluate (package k).productionList (package k).graph fuel v).length ≤
      1+(package k).graph.PATHS.length*(3*k+1) := by
  have h := raw_length_bound (package k).productionList (package k).graph fuel v 1 (kappa_one k fuel v hv)
  simp only [one_mul] at h
  exact h.trans (Nat.add_le_add_left (word_total k) 1)

theorem route_words (k fuel : Nat) (v : Vertex) (hv : v ∈ (package k).graph.NODES)
    (r : _root_.DLDS.Flow.Routes.Route) (hr : r ∈ DLDS.Flow.ProductionRows.evaluate (package k).productionList (package k).graph fuel v) :
    r.2.length ≤ 3*k+1 := by
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp hv
  exact DLDS.Flow.Size.hc_route_word_bound k fuel prior r ho ((hc_routes k fuel prior ho r).mp hr)

end DLDS.Flow.Compact
