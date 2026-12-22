import DLDS.Compression.SharingFamily.Coherence

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Flow DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Compression.SharingFamily.Preservation


theorem and_true {a b : Bool} : (a && b)=true ↔ a=true ∧ b=true := by simp

theorem filtered_numbers (xs : List Vertex) (u v fresh : Vertex)
    (number : fresh.NUMBER=u.NUMBER) (prior : (xs.map Vertex.NUMBER).Nodup) :
    (((xs.filter fun x=>x != v).map fun x=>if x==u then fresh else x).map Vertex.NUMBER).Nodup := by
  have eq : (((xs.filter fun x=>x != v).map fun x=>if x==u then fresh else x).map Vertex.NUMBER)=
      (xs.filter fun x=>x != v).map Vertex.NUMBER := by
    rw [List.map_map]
    apply List.map_congr_left
    intro x hx
    by_cases h : x=u <;> simp [h,number]
  rw [eq]
  exact prior.sublist (List.filter_sublist.map Vertex.NUMBER)

theorem joint_numbers (s : State) (u v : Vertex) (z : State)
    (prior : (s.graph.NODES.map Vertex.NUMBER).Nodup) (chosen : joint s u v=some z) :
    (z.graph.NODES.map Vertex.NUMBER).Nodup := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error message => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact filtered_numbers s.graph.NODES u v (DLDS.Compression.Contraction.replacement u v) rfl prior

theorem prior_mde_numbers (s : State) (u v : Vertex) (tag : DLDS.Compression.MdeTranscription.Rule) (d : Graph)
    (prior : (s.graph.NODES.map Vertex.NUMBER).Nodup)
    (chosen : DLDS.Compression.MixedEliminationContraction.applyPair s.graph u v=some (tag,d)) :
    ((mdeState s u v d).graph.NODES.map Vertex.NUMBER).Nodup := by
  unfold DLDS.Compression.MixedEliminationContraction.applyPair at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals cases chosen; exact filtered_numbers s.graph.NODES u v (DLDS.Compression.MixedEliminationContraction.replacement u v) rfl prior

theorem extended_numbers (s : State) (u v : Vertex) (z : State)
    (prior : (s.graph.NODES.map Vertex.NUMBER).Nodup) (chosen : mdeExtended s u v=some z) :
    (z.graph.NODES.map Vertex.NUMBER).Nodup := by
  unfold mdeExtended at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals cases chosen; exact filtered_numbers s.graph.NODES u v (DLDS.Compression.MixedEliminationContraction.replacement u v) rfl prior


end DLDS.Compression.SharingFamily.Preservation
