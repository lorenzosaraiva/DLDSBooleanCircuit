import DLDS.Flow.Certificate.SubsetVerification

 

namespace DLDS.Size.ContextCertificate
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Compression.HorizontalCompressionInput DLDS.Flow.Certificate


theorem stored_member_row (c : _root_.DLDS.Flow.Certificate) (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) (member : r ∈ _root_.DLDS.Flow.Certificate.row c v) :
    ∃ row ∈ c.rows, row.1=v ∧ r∈row.2 := by
  unfold _root_.DLDS.Flow.Certificate.row DLDS.Flow.Kernel.lookup _root_.DLDS.Flow.Routes.Rows.lookup? at member
  cases found : c.rows.find? (fun row => row.1==v) with
  | none => simp [found] at member
  | some row =>
    obtain ⟨test,xs,ys,eq,before⟩ := List.find?_eq_some_iff_append.mp found
    refine ⟨row,List.mem_of_find?_eq_some found,?_,?_⟩
    · exact beq_iff_eq.mp test
    · simpa [found] using member


end DLDS.Size.ContextCertificate
