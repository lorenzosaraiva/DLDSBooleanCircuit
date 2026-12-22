import DLDS.Compression.SharingFamily.MUEPhase.BodySchema
import DLDS.Compression.SharingFamily.MUEPhase.OrderedInputs
import DLDS.Compression.SharingFamily.Uniform.ConeLive
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.IntroductionTrace

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.HorizontalCompressionInput
open scoped List
namespace DLDS.Compression.Ancestry.Uniform

theorem increasing_number_order {xs : List Vertex} {a b : Vertex}
    (increasing : xs.Pairwise (fun x y=>x.NUMBER<y.NUMBER))
    (ha : a∈xs) (hb : b∈xs) (number : a.NUMBER<b.NUMBER) : [a,b]<+xs := by
  induction xs with
  | nil => cases ha
  | cons x xs ih =>
    have sorted := List.pairwise_cons.mp increasing
    rcases List.mem_cons.mp ha with eqA|tailA
    · rcases List.mem_cons.mp hb with eqB|tailB
      · rw [eqA,eqB] at number; omega
      · simpa only [eqA] using (List.singleton_sublist.mpr tailB).cons₂ x
    · rcases List.mem_cons.mp hb with eqB|tailB
      · have reverse := sorted.1 a tailA; rw [eqB] at number; omega
      · exact (ih sorted.2 tailA tailB).cons x

theorem number_lt_of_pair {xs : List Vertex} {a b : Vertex}
    (increasing : xs.Pairwise (fun x y=>x.NUMBER<y.NUMBER))
    (pair : (a,b)∈DLDS.Compression.Adaptive.pairs xs) : a.NUMBER<b.NUMBER := by
  have sorted := increasing.sublist (pair_vertices_order pair)
  simpa using sorted

theorem initial_numbers_increasing (k : Nat) :
    (initial k).graph.NODES.Pairwise (fun x y=>x.NUMBER<y.NUMBER) := by
  have mapped : ((initial k).graph.NODES.map Vertex.NUMBER).Pairwise (fun x y=>x<y) := by
    change ((encodeNDTreeAt (DLDS.Size.SharingFamily.tree k) 0 1).nodes.map Vertex.NUMBER).Pairwise (fun x y=>x<y)
    rw [encodeNDTreeAt_node_numbers]
    exact List.pairwise_lt_range'
  simpa only [List.pairwise_map] using mapped

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem initial_ordered_inputs (k : Nat) : OrderedInputs (initial k).graph := by
  intro a b pair e he endEq
  have facts := DLDS.Compression.Adaptive.pair_sound (initial k).graph.NODES a b pair
  have frame := initial_frame k
  have increasing := initial_numbers_increasing k
  have number := number_lt_of_pair increasing pair
  obtain ⟨x,q,hq,input,hi,edgeEq⟩ := DLDS.Compression.CoherentQuotient.tree_presented (DLDS.Size.SharingFamily.tree k) e he
  have xb : x=b := (congrArg Deduction.END edgeEq).trans endEq
  subst x
  subst e
  obtain ⟨p,hp⟩ := covered_selected frame (initial_covered k).1 a facts.1
  have leftNotIntro : introRule p=false := by
    cases flag : introRule p with
    | false => rfl
    | true =>
      have same := initial_intro_levels k (a,p) hp.1 flag b facts.2.1 facts.2.2.2.1.symm
      exact False.elim (facts.2.2.1 same.symm)
  have rightNotIntro : introRule q=false := by
    cases flag : introRule q with
    | false => rfl
    | true =>
      have same := initial_intro_levels k (b,q) hq flag a facts.1 facts.2.2.2.1
      exact False.elim (facts.2.2.1 same)
  obtain ⟨y,hy,formula,less⟩ := body_pattern_earlier
    (initial_entry_pattern k a p hp.1 leftNotIntro)
    (initial_entry_pattern k b q hq rightNotIntro) facts.2.2.2.2 number input.port
      (List.mem_map.mpr ⟨input,hi,rfl⟩)
  obtain ⟨use,hu,rfl⟩ := List.mem_map.mp hy
  have leftEdge := selected_edge hp use hu
  have leftListed := (frame.incidence.attached _ leftEdge).1
  have rightListed := (frame.incidence.attached _ he).1
  have leftLevel := frame.levels _ leftEdge
  have rightLevel := frame.levels _ he
  change use.port.LEVEL=a.LEVEL+1 at leftLevel
  change input.port.LEVEL=b.LEVEL+1 at rightLevel
  refine ⟨use.edge id a,leftEdge,rfl,?_⟩
  change (use.port,input.port)∈DLDS.Compression.Adaptive.pairs (initial k).graph.NODES
  exact pair_of_vertices_order (increasing_number_order increasing leftListed rightListed less)
    (by intro eq; rw [eq] at less; omega) (by omega) formula


end DLDS.Compression.Ancestry.AncestrySchedule
