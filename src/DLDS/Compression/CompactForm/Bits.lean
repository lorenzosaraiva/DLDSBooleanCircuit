import DLDS.Compression.CompactForm.Rows

 

namespace DLDS.Compression.ContractionScan
open DLDS.Flow DLDS.Size DLDS.Size.CompactProof DLDS.Encoding.BitCost
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness
open DLDS.Flow.OccurrenceCoverage DLDS.Compression.HorizontalCompressionInput
open DLDS.Size.SharingFamily (graphCertificate)

private theorem compressPairwise_projected_palette (t : DLDS.NaturalDeduction.Tree) :
    let d := compressPairwiseCompact t
    (∀ e ∈ d.EDGES, e.COLOUR.size ≤ t.height+2) ∧
    (∀ a ∈ d.PATHS, ∀ c ∈ a.COLOURS, c.size ≤ t.height+2) := by
  have bound (c : Nat) (hc : c ≤ 2*t.nodeCount) : c.size ≤ t.height+2 := by
    have tree := PastErasure.tree_binary_bound t
    apply Nat.size_le.mpr
    rw [show t.height+2=t.height+1+1 by omega,pow_succ]; omega
  constructor
  · intro e he
    obtain ⟨p,hp,rfl⟩ := List.mem_map.mp he
    exact bound _ ((compressPairwise_colour_budget t p hp).trans (Nat.mul_le_mul_left _ (Nat.sub_le ..)))
  · intro a ha c hc
    obtain ⟨p,hp,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp ha)
    exact bound _ ((compressPairwise_letter_limits t).2 p hp c hc)

private theorem projected_palette (t : DLDS.NaturalDeduction.Tree) :
    let d := compressCompact t
    (∀ e ∈ d.EDGES, e.COLOUR.size ≤ t.height+2) ∧
    (∀ a ∈ d.PATHS, ∀ c ∈ a.COLOURS, c.size ≤ t.height+2) := by
  have bound (c : Nat) (hc : c ≤ 2*t.nodeCount) : c.size ≤ t.height+2 := by
    have tree := PastErasure.tree_binary_bound t
    apply Nat.size_le.mpr
    rw [show t.height+2=t.height+1+1 by omega,pow_succ]; omega
  constructor
  · intro e he
    obtain ⟨p,hp,rfl⟩ := List.mem_map.mp he
    exact bound _ ((colour_budget t p hp).trans (Nat.mul_le_mul_left _ (Nat.sub_le ..)))
  · intro a ha c hc
    obtain ⟨p,hp,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp ha)
    exact bound _ ((letter_limits t).2 p hp c hc)

private theorem compressPairwise_projected_label (t : DLDS.NaturalDeduction.Tree) (e : Deduction) (he : e∈(compressPairwiseCompact t).EDGES) :
    e.DEPENDENCY.Nodup ∧ ∀ f ∈ e.DEPENDENCY, f ∈ (compressPairwiseCompact t).NODES.map Vertex.FORMULA := by
  obtain ⟨prior,hp,rfl⟩ := List.mem_map.mp he
  change prior.DEPENDENCY.Nodup ∧ ∀ f∈prior.DEPENDENCY, _
  obtain emp|⟨p,_,_,eq⟩ := compressPairwise_edge_context t prior hp
  · simp [emp]
  rw [←eq]
  refine ⟨(normalizeDep_canonical _).1,?_⟩
  intro f hf
  obtain ⟨port,form,_⟩ := leaf_of_member (context_in_leaves t p (List.mem_toFinset.mpr hf))
  obtain ⟨v,hv,_,_,formula⟩ := (compressPairwise_ownership t).assigned port
  exact List.mem_map.mpr ⟨PastErasure.vertex v,List.mem_map.mpr ⟨_,hv,rfl⟩,formula.trans form⟩

private theorem projected_label (t : DLDS.NaturalDeduction.Tree) (e : Deduction) (he : e∈(compressCompact t).EDGES) :
    e.DEPENDENCY.Nodup ∧ ∀ f ∈ e.DEPENDENCY, f ∈ (compressCompact t).NODES.map Vertex.FORMULA := by
  obtain ⟨prior,hp,rfl⟩ := List.mem_map.mp he
  change prior.DEPENDENCY.Nodup ∧ ∀ f∈prior.DEPENDENCY, _
  obtain emp|⟨p,_,_,eq⟩ := compress_edge_context t prior hp
  · simp [emp]
  rw [←eq]
  refine ⟨(normalizeDep_canonical _).1,?_⟩
  intro f hf
  obtain ⟨port,form,_⟩ := leaf_of_member (context_in_leaves t p (List.mem_toFinset.mpr hf))
  obtain ⟨v,hv,_,_,formula⟩ := (compressed_ownership t).assigned port
  exact List.mem_map.mpr ⟨PastErasure.vertex v,List.mem_map.mpr ⟨_,hv,rfl⟩,formula.trans form⟩

private theorem compressPairwise_projected_vertex (t : DLDS.NaturalDeduction.Tree) (x : Vertex) (hx : x ∈ (compressPairwiseCompact t).NODES) :
    DLDS.Encoding.BitCost.Cost.vertex x ≤ vertexBits (compressPairwiseCompact t).NODES.length (largestFormula (compressPairwiseCompact t)) := by
  have size : t.height+1 ≤ (compressPairwiseCompact t).NODES.length := compressPairwise_compact_height_vertices t
  have f := listed_formula_bits _ x.FORMULA (List.mem_map.mpr ⟨x,hx,rfl⟩)
  obtain ⟨v,hv,rfl⟩ := List.mem_map.mp hx
  have num := compressPairwise_number_bits t v hv
  have lev := (DLDS.Size.GraphSymbolSize.level_le _ v hv).trans (compressPairwise_output_dimensions t).1
  have headerBound : DLDS.Encoding.BitCost.Cost.numeral v.LEVEL ≤ 2*v.LEVEL+1 := DLDS.Encoding.BitCost.Bounds.numeral_prefix v.LEVEL
  change DLDS.Encoding.BitCost.Cost.formula v.FORMULA ≤ _ at f
  change DLDS.Encoding.BitCost.Cost.numeral v.NUMBER+DLDS.Encoding.BitCost.Cost.numeral v.LEVEL+DLDS.Encoding.BitCost.Cost.formula v.FORMULA+2+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral [] ≤ _
  simp only [DLDS.Encoding.BitCost.Cost.list,List.length_nil,List.map_nil,List.sum_nil,Nat.add_zero]
  unfold vertexBits DLDS.Encoding.BitCost.Cost.numeral at *
  simp only [Nat.size_zero,Nat.mul_zero,Nat.zero_add] at *
  omega

private theorem projected_vertex (t : DLDS.NaturalDeduction.Tree) (x : Vertex) (hx : x ∈ (compressCompact t).NODES) :
    DLDS.Encoding.BitCost.Cost.vertex x ≤ vertexBits (compressCompact t).NODES.length (largestFormula (compressCompact t)) := by
  have size : t.height+1 ≤ (compressCompact t).NODES.length := compact_height_vertices t
  have f := listed_formula_bits _ x.FORMULA (List.mem_map.mpr ⟨x,hx,rfl⟩)
  obtain ⟨v,hv,rfl⟩ := List.mem_map.mp hx
  have num := compressed_number_bits t v hv
  have lev := (DLDS.Size.GraphSymbolSize.level_le _ v hv).trans (output_dimensions t).1
  have headerBound : DLDS.Encoding.BitCost.Cost.numeral v.LEVEL ≤ 2*v.LEVEL+1 := DLDS.Encoding.BitCost.Bounds.numeral_prefix v.LEVEL
  change DLDS.Encoding.BitCost.Cost.formula v.FORMULA ≤ _ at f
  change DLDS.Encoding.BitCost.Cost.numeral v.NUMBER+DLDS.Encoding.BitCost.Cost.numeral v.LEVEL+DLDS.Encoding.BitCost.Cost.formula v.FORMULA+2+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral [] ≤ _
  simp only [DLDS.Encoding.BitCost.Cost.list,List.length_nil,List.map_nil,List.sum_nil,Nat.add_zero]
  unfold vertexBits DLDS.Encoding.BitCost.Cost.numeral at *
  simp only [Nat.size_zero,Nat.mul_zero,Nat.zero_add] at *
  omega

private theorem compressPairwise_projected_residual (t : DLDS.NaturalDeduction.Tree) (word : ColourPath) (allowed : DLDS.Flow.FlowSize.ResidualAllowed (compressPairwiseCompact t) word) :
    DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral word ≤ residualBits (compressPairwiseCompact t).NODES.length (DLDS.Flow.FlowSize.wordTotal (compressPairwiseCompact t)) := by
  let d := (compressPairwiseCompact t)
  have h := compressPairwise_compact_height_vertices t
  have maxcol (a : Ancestral) (ha : a ∈ d.PATHS) (c : Nat) (hc : c ∈ a.COLOURS) :
      DLDS.Encoding.BitCost.Cost.numeral c ≤ identifierBits d.NODES.length := by
    have cc := (compressPairwise_projected_palette t).2 a ha c hc
    unfold identifierBits DLDS.Encoding.BitCost.Cost.numeral
    change t.height+1 ≤ d.NODES.length at h
    omega
  rcases allowed with rfl|⟨a,ha,suff⟩
  · simp [DLDS.Encoding.BitCost.Cost.list,DLDS.Encoding.BitCost.Cost.numeral,residualBits]
  · have len : a.COLOURS.length ≤ DLDS.Flow.FlowSize.wordTotal d := length_charge (List.mem_map.mpr ⟨a,ha,rfl⟩)
    exact (DLDS.Flow.Compact.list_bits_bound word _ _ (fun c hc => maxcol a ha c (suff.subset hc))).trans
      (Nat.add_le_add_left (Nat.mul_le_mul_right _ (suff.length_le.trans len)) 1)

private theorem projected_residual (t : DLDS.NaturalDeduction.Tree) (word : ColourPath) (allowed : DLDS.Flow.FlowSize.ResidualAllowed (compressCompact t) word) :
    DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral word ≤ residualBits (compressCompact t).NODES.length (DLDS.Flow.FlowSize.wordTotal (compressCompact t)) := by
  let d := (compressCompact t)
  have h := compact_height_vertices t
  have maxcol (a : Ancestral) (ha : a ∈ d.PATHS) (c : Nat) (hc : c ∈ a.COLOURS) :
      DLDS.Encoding.BitCost.Cost.numeral c ≤ identifierBits d.NODES.length := by
    have cc := (projected_palette t).2 a ha c hc
    unfold identifierBits DLDS.Encoding.BitCost.Cost.numeral
    change t.height+1 ≤ d.NODES.length at h
    omega
  rcases allowed with rfl|⟨a,ha,suff⟩
  · simp [DLDS.Encoding.BitCost.Cost.list,DLDS.Encoding.BitCost.Cost.numeral,residualBits]
  · have len : a.COLOURS.length ≤ DLDS.Flow.FlowSize.wordTotal d := length_charge (List.mem_map.mpr ⟨a,ha,rfl⟩)
    exact (DLDS.Flow.Compact.list_bits_bound word _ _ (fun c hc => maxcol a ha c (suff.subset hc))).trans
      (Nat.add_le_add_left (Nat.mul_le_mul_right _ (suff.length_le.trans len)) 1)

private theorem compressPairwise_projected_graph_bits (t : DLDS.NaturalDeduction.Tree) (formed : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let d := (compressPairwiseCompact t)
    DLDS.Encoding.BitCost.Cost.graph d ≤ graphBits d.NODES.length d.EDGES.length d.PATHS.length (DLDS.Flow.FlowSize.wordTotal d) (largestFormula d) := by
  let d := (compressPairwiseCompact t)
  let V := d.NODES.length
  let F := largestFormula d
  let W := DLDS.Flow.FlowSize.wordTotal d
  let b := vertexBits V F
  have supp := Compact.graph_supported _ (compressPairwise_incidence t formed closed).2.1
  have vn := DLDS.Flow.Compact.list_bits_bound d.NODES _ _ (compressPairwise_projected_vertex t)
  have ed (e : Deduction) (he : e ∈ d.EDGES) : DLDS.Encoding.BitCost.Cost.deduction e ≤ 2*b+identifierBits V+dependencyBits V F := by
    have s : DLDS.Encoding.BitCost.Cost.vertex e.START ≤ b := compressPairwise_projected_vertex t _ (supp.1 _ he).1
    have z : DLDS.Encoding.BitCost.Cost.vertex e.END ≤ b := compressPairwise_projected_vertex t _ (supp.1 _ he).2
    have l := compressPairwise_projected_label t e he
    have dep : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula e.DEPENDENCY ≤ dependencyBits V F :=
      dependency_field_bits d _ l.1 (fun _ hh => l.2 _ hh)
    have co := (compressPairwise_projected_palette t).1 e he
    have height : t.height+1 ≤ V := compressPairwise_compact_height_vertices t
    unfold DLDS.Encoding.BitCost.Cost.deduction DLDS.Encoding.BitCost.Cost.numeral identifierBits
    omega
  have an (a : Ancestral) (ha : a ∈ d.PATHS) : DLDS.Encoding.BitCost.Cost.ancestor a ≤ 2*b+residualBits V W := by
    have s : DLDS.Encoding.BitCost.Cost.vertex a.START ≤ b := compressPairwise_projected_vertex t _ (supp.2 _ ha).1
    have z : DLDS.Encoding.BitCost.Cost.vertex a.END ≤ b := compressPairwise_projected_vertex t _ (supp.2 _ ha).2
    have words : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral a.COLOURS ≤ residualBits V W :=
      compressPairwise_projected_residual t _ (Or.inr ⟨a,ha,⟨[],rfl⟩⟩)
    unfold DLDS.Encoding.BitCost.Cost.ancestor
    omega
  have es := DLDS.Flow.Compact.list_bits_bound d.EDGES _ _ ed
  have as' := DLDS.Flow.Compact.list_bits_bound d.PATHS _ _ an
  change DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.vertex d.NODES+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.deduction d.EDGES+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.ancestor d.PATHS ≤ _
  change _ ≤ 3+V*(2+b)+d.EDGES.length*(2+2*b+identifierBits V+dependencyBits V F)+d.PATHS.length*(2+2*b+residualBits V W)
  change DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.vertex d.NODES ≤ 1+V*(2+b) at vn
  simp only [←Nat.add_assoc] at es as'
  exact (Nat.add_le_add (Nat.add_le_add vn es) as').trans (by omega)

private theorem projected_graph_bits (t : DLDS.NaturalDeduction.Tree) (formed : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let d := (compressCompact t)
    DLDS.Encoding.BitCost.Cost.graph d ≤ graphBits d.NODES.length d.EDGES.length d.PATHS.length (DLDS.Flow.FlowSize.wordTotal d) (largestFormula d) := by
  let d := (compressCompact t)
  let V := d.NODES.length
  let F := largestFormula d
  let W := DLDS.Flow.FlowSize.wordTotal d
  let b := vertexBits V F
  have supp := Compact.graph_supported _ (compressed_incidence t formed closed).2.1
  have vn := DLDS.Flow.Compact.list_bits_bound d.NODES _ _ (projected_vertex t)
  have ed (e : Deduction) (he : e ∈ d.EDGES) : DLDS.Encoding.BitCost.Cost.deduction e ≤ 2*b+identifierBits V+dependencyBits V F := by
    have s : DLDS.Encoding.BitCost.Cost.vertex e.START ≤ b := projected_vertex t _ (supp.1 _ he).1
    have z : DLDS.Encoding.BitCost.Cost.vertex e.END ≤ b := projected_vertex t _ (supp.1 _ he).2
    have l := projected_label t e he
    have dep : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula e.DEPENDENCY ≤ dependencyBits V F :=
      dependency_field_bits d _ l.1 (fun _ hh => l.2 _ hh)
    have co := (projected_palette t).1 e he
    have height : t.height+1 ≤ V := compact_height_vertices t
    unfold DLDS.Encoding.BitCost.Cost.deduction DLDS.Encoding.BitCost.Cost.numeral identifierBits
    omega
  have an (a : Ancestral) (ha : a ∈ d.PATHS) : DLDS.Encoding.BitCost.Cost.ancestor a ≤ 2*b+residualBits V W := by
    have s : DLDS.Encoding.BitCost.Cost.vertex a.START ≤ b := projected_vertex t _ (supp.2 _ ha).1
    have z : DLDS.Encoding.BitCost.Cost.vertex a.END ≤ b := projected_vertex t _ (supp.2 _ ha).2
    have words : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral a.COLOURS ≤ residualBits V W :=
      projected_residual t _ (Or.inr ⟨a,ha,⟨[],rfl⟩⟩)
    unfold DLDS.Encoding.BitCost.Cost.ancestor
    omega
  have es := DLDS.Flow.Compact.list_bits_bound d.EDGES _ _ ed
  have as' := DLDS.Flow.Compact.list_bits_bound d.PATHS _ _ an
  change DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.vertex d.NODES+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.deduction d.EDGES+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.ancestor d.PATHS ≤ _
  change _ ≤ 3+V*(2+b)+d.EDGES.length*(2+2*b+identifierBits V+dependencyBits V F)+d.PATHS.length*(2+2*b+residualBits V W)
  change DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.vertex d.NODES ≤ 1+V*(2+b) at vn
  simp only [←Nat.add_assoc] at es as'
  exact (Nat.add_le_add (Nat.add_le_add vn es) as').trans (by omega)

theorem _root_.DLDS.Compression.compressPairwise_compact_bit_bound (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let d := compressPairwiseCompact t
    let c := graphCertificate d
    graphCertificateBits d c ≤ packageBits d.NODES.length d.EDGES.length d.PATHS.length
      (FlowSize.wordTotal d) (largestFormula d) (routeCount c) := by
  let d := compressPairwiseCompact t
  let c := graphCertificate d
  let V := d.NODES.length
  let E := d.EDGES.length
  let A := d.PATHS.length
  let F := largestFormula d
  let W := FlowSize.wordTotal d
  let R := routeCount c
  let B := graphBits V E A W F
  have graph : Cost.graph d ≤ B := compressPairwise_projected_graph_bits t wf closed
  have valid := (_root_.DLDS.Compression.compressPairwise_compact_valid t wf closed).1
  have rows := complete_rows valid
  have line (row : Vertex × List _root_.DLDS.Flow.Routes.Route) (mem : row ∈ c.rows) :
      DLDS.Encoding.BitCost.Cost.row row ≤ vertexBits V F+1+R*(2+(dependencyBits V F+residualBits V W)) := by
    have count : row.2.length ≤ R := length_charge (List.mem_map.mpr ⟨row,mem,rfl⟩)
    rw [show c.rows=_ from rows] at mem
    obtain ⟨v,hv,rfl⟩ := List.mem_map.mp mem
    let rs := DLDS.Flow.ProductionRows.evaluate (productions d) d (stdFuel d) v
    have value (r : _root_.DLDS.Flow.Routes.Route) (hr : r ∈ rs) : DLDS.Encoding.BitCost.Cost.route r ≤ dependencyBits V F+residualBits V W := by
      obtain ⟨ch,inc,wr⟩ := route_fields (productions d) d valid.1 (stdFuel d) v hv r hr
      exact Nat.add_le_add (dependency_field_bits d r.1 ch.1 inc) (compressPairwise_projected_residual t _ wr)
    have rsBound := (DLDS.Flow.Compact.list_bits_bound rs DLDS.Encoding.BitCost.Cost.route _ value).trans
      (Nat.add_le_add_left (Nat.mul_le_mul_right _ count) 1)
    have vb : DLDS.Encoding.BitCost.Cost.vertex v ≤ vertexBits V F := compressPairwise_projected_vertex t v hv
    change DLDS.Encoding.BitCost.Cost.vertex v+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.route rs ≤ _
    omega
  have rowsCost := DLDS.Flow.Compact.list_bits_bound c.rows DLDS.Encoding.BitCost.Cost.row _ line
  have len : c.rows.length=V := by rw [show c.rows=_ from rows,List.length_map]
  rw [len] at rowsCost

  change graphCertificateBits d c ≤ _
  rw [graphCertificateBits,graph_length,certificate_length]
  change Cost.graph d + (Cost.graph d + Cost.list Cost.row c.rows) ≤ packageBits V E A W F R
  change _ ≤ 2*B+(1+(V*(1+E+E^2)*(A+2))*(8+4*B))+
    (1+V*(2+vertexBits V F+1+R*(2+(dependencyBits V F+residualBits V W))))
  simp only [←Nat.add_assoc] at rowsCost ⊢
  omega

theorem _root_.DLDS.Compression.compress_compact_bit_bound (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let d := compressCompact t
    let c := graphCertificate d
    graphCertificateBits d c ≤ packageBits d.NODES.length d.EDGES.length d.PATHS.length
      (FlowSize.wordTotal d) (largestFormula d) (routeCount c) := by
  by_cases rulesAccepted : accepted t (compressRules t) = true
  ·
    let d := compressCompact t
    let c := graphCertificate d
    let V := d.NODES.length
    let E := d.EDGES.length
    let A := d.PATHS.length
    let F := largestFormula d
    let W := FlowSize.wordTotal d
    let R := routeCount c
    let B := graphBits V E A W F
    have graph : Cost.graph d ≤ B := projected_graph_bits t wf closed
    have valid := (_root_.DLDS.Compression.compress_compact_valid t wf closed).1
    have rows := complete_rows valid
    have line (row : Vertex × List _root_.DLDS.Flow.Routes.Route) (mem : row ∈ c.rows) :
        DLDS.Encoding.BitCost.Cost.row row ≤ vertexBits V F+1+R*(2+(dependencyBits V F+residualBits V W)) := by
      have count : row.2.length ≤ R := length_charge (List.mem_map.mpr ⟨row,mem,rfl⟩)
      rw [show c.rows=_ from rows] at mem
      obtain ⟨v,hv,rfl⟩ := List.mem_map.mp mem
      let rs := DLDS.Flow.ProductionRows.evaluate (productions d) d (stdFuel d) v
      have value (r : _root_.DLDS.Flow.Routes.Route) (hr : r ∈ rs) : DLDS.Encoding.BitCost.Cost.route r ≤ dependencyBits V F+residualBits V W := by
        obtain ⟨ch,inc,wr⟩ := route_fields (productions d) d valid.1 (stdFuel d) v hv r hr
        exact Nat.add_le_add (dependency_field_bits d r.1 ch.1 inc) (projected_residual t _ wr)
      have rsBound := (DLDS.Flow.Compact.list_bits_bound rs DLDS.Encoding.BitCost.Cost.route _ value).trans
        (Nat.add_le_add_left (Nat.mul_le_mul_right _ count) 1)
      have vb : DLDS.Encoding.BitCost.Cost.vertex v ≤ vertexBits V F := projected_vertex t v hv
      change DLDS.Encoding.BitCost.Cost.vertex v+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.route rs ≤ _
      omega
    have rowsCost := DLDS.Flow.Compact.list_bits_bound c.rows DLDS.Encoding.BitCost.Cost.row _ line
    have len : c.rows.length=V := by rw [show c.rows=_ from rows,List.length_map]
    rw [len] at rowsCost

    change graphCertificateBits d c ≤ _
    rw [graphCertificateBits,graph_length,certificate_length]
    change Cost.graph d + (Cost.graph d + Cost.list Cost.row c.rows) ≤ packageBits V E A W F R
    change _ ≤ 2*B+(1+(V*(1+E+E^2)*(A+2))*(8+4*B))+
      (1+V*(2+vertexBits V F+1+R*(2+(dependencyBits V F+residualBits V W))))
    simp only [←Nat.add_assoc] at rowsCost ⊢
    omega
  · simp only [compressCompact, compress_eq_compressPairwise_of_not_accepted t rulesAccepted] at *
    exact compressPairwise_compact_bit_bound t wf closed
theorem _root_.DLDS.Compression.compressPairwise_compact_checker_bound (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let d := compressPairwiseCompact t
    let c := graphCertificate d
    let S := packageBits d.NODES.length d.EDGES.length d.PATHS.length (FlowSize.wordTotal d) (largestFormula d) (routeCount c)
    (verifyRun t.conclusion (DLDS.Encoding.encode ⟨d,productions d,c⟩)).2 ≤ receiverBudget (1+S+productionBitBound S+S) := by
  obtain ⟨v,hv,formula⟩ := (_root_.DLDS.Compression.compressPairwise_compact_valid t wf closed).2
  exact reconstructed_receiver_bound _ _ _ _ (_root_.DLDS.Compression.compressPairwise_compact_bit_bound t wf closed) ⟨v,hv.1,formula⟩

theorem _root_.DLDS.Compression.compress_compact_checker_bound (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    let d := compressCompact t
    let c := graphCertificate d
    let S := packageBits d.NODES.length d.EDGES.length d.PATHS.length (FlowSize.wordTotal d) (largestFormula d) (routeCount c)
    (verifyRun t.conclusion (DLDS.Encoding.encode ⟨d,productions d,c⟩)).2 ≤ receiverBudget (1+S+productionBitBound S+S) := by
  by_cases rulesAccepted : accepted t (compressRules t) = true
  ·
    obtain ⟨v,hv,formula⟩ := (_root_.DLDS.Compression.compress_compact_valid t wf closed).2
    exact reconstructed_receiver_bound _ _ _ _ (_root_.DLDS.Compression.compress_compact_bit_bound t wf closed) ⟨v,hv.1,formula⟩
  · simp only [compressCompact, compress_eq_compressPairwise_of_not_accepted t rulesAccepted] at *
    exact compressPairwise_compact_checker_bound t wf closed
end DLDS.Compression.ContractionScan
