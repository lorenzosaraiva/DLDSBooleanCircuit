import DLDS.Compression.SharingFamily.MUEPhase.PositiveColours

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

def AboveUnique (d : Graph) (level : Nat) : Prop := ∀e∈d.EDGES,∀f∈d.EDGES,
  level<e.START.LEVEL → e.START=f.START → e=f

def recolourWord (d : Graph) (selected : Deduction) (x : Vertex) : ColourPath→ColourPath
  | [] => []
  | c::tail =>
    if selected.START.LEVEL<x.LEVEL then
      match d.EDGES.find? (fun e=>e.START==x && e.COLOUR==c) with
      | none => c::tail
      | some e => c::recolourWord d selected e.END tail
    else if x==selected.START && c==selected.COLOUR then 0::tail else c::tail

theorem recolour_word_length (d : Graph) (selected : Deduction) (x : Vertex) (w : ColourPath) :
    (recolourWord d selected x w).length=w.length := by
  induction w generalizing x with
  | nil => rfl
  | cons c tail ih =>
    simp only [recolourWord]
    split
    · split
      · rfl
      · simp only [List.length_cons,ih]
    · split <;> rfl

theorem recolour_word_empty (d : Graph) (selected : Deduction) (x : Vertex) (w : ColourPath) :
    (recolourWord d selected x w).isEmpty=w.isEmpty := by
  cases w with
  | nil => rfl
  | cons c tail => simp only [recolourWord]; split <;> split <;> rfl

theorem recolour_word_below (d : Graph) (selected : Deduction) (x : Vertex)
    (below : x.LEVEL<selected.START.LEVEL) (w : ColourPath) : recolourWord d selected x w=w := by
  have different : x≠selected.START := by intro eq; rw [eq] at below; omega
  cases w <;> simp [recolourWord,show ¬selected.START.LEVEL<x.LEVEL by omega,different]

theorem find_edge_above (d : Graph) (level : Nat) (unique : AboveUnique d level)
    (e : Deduction) (member : e∈d.EDGES) (above : level<e.START.LEVEL) :
    d.EDGES.find? (fun f=>f.START==e.START && f.COLOUR==e.COLOUR)=some e := by
  cases found : d.EDGES.find? (fun f=>f.START==e.START && f.COLOUR==e.COLOUR) with
  | none =>
    have impossible := List.find?_eq_none.mp found e member
    simp at impossible
  | some f =>
    have checks := List.find?_some found
    have source : f.START=e.START := by simpa using (DLDS.Compression.SharingFamily.Preservation.and_true.mp checks).1
    have same := unique e member f (List.mem_of_find?_eq_some found) above source.symm
    rw [same]

/-- Every real image has the same transformed word, independently of its
anchor. This is the compatibility used for two premises with one tail. -/
theorem recolour_image_word (d : Graph) (selected : Deduction)
    (levels : _root_.DLDS.Flow.UnitLevels d) (positive : 0<selected.COLOUR) (listed : selected∈d.EDGES)
    (colours : PositiveUnique d) (aboveUnique : AboveUnique d selected.START.LEVEL)
    (x : Vertex) (word : ColourPath) (anchor : Vertex) (out : ColourPath)
    (member : out∈DLDS.Compression.JointRecolour.images d selected x word anchor) : out=recolourWord d selected x word := by
  induction word generalizing x out with
  | nil =>
    simp only [DLDS.Compression.JointRecolour.images] at member
    split at member
    · exact List.mem_singleton.mp member
    · contradiction
  | cons c tail ih =>
    simp only [DLDS.Compression.JointRecolour.images,List.mem_flatMap,List.mem_filter,List.mem_map] at member
    obtain ⟨e,⟨he,checks⟩,w,hw,rfl⟩ := member
    have source : e.START=x := by simpa using (DLDS.Compression.SharingFamily.Preservation.and_true.mp checks).1
    have colour : e.COLOUR=c := by simpa using (DLDS.Compression.SharingFamily.Preservation.and_true.mp checks).2
    have level := levels e he
    rw [ih e.END w hw]
    by_cases above : selected.START.LEVEL<x.LEVEL
    · have search : d.EDGES.find? (fun f=>f.START==x && f.COLOUR==c)=some e := by
        simpa only [source,colour] using find_edge_above d selected.START.LEVEL aboveUnique e he (source ▸ above)
      have different : e≠selected := by intro eq; rw [eq] at source; rw [←source] at above; omega
      simp [recolourWord,above,search,DLDS.Compression.JointRecolour.edgeMap,different,colour]
    · have below : e.END.LEVEL<selected.START.LEVEL := by rw [source] at level; omega
      rw [recolour_word_below d selected e.END below]
      by_cases chosen : x=selected.START ∧ c=selected.COLOUR
      · have same : e=selected := colours e he selected listed (source.trans chosen.1)
          (colour.trans chosen.2) (by omega)
        simp [recolourWord,above,chosen.1,chosen.2,DLDS.Compression.JointRecolour.edgeMap,same]
      · have different : e≠selected := by intro eq; subst e; exact chosen ⟨source.symm,colour.symm⟩
        simp only [recolourWord,above,↓reduceIte,DLDS.Compression.JointRecolour.edgeMap,beq_eq_false_iff_ne.mpr different,
          Bool.false_eq_true,ite_false,colour]
        have test : (x==selected.START && c==selected.COLOUR)=false := by
          apply Bool.eq_false_iff.mpr
          intro h
          exact chosen ⟨eq_of_beq (DLDS.Compression.SharingFamily.Preservation.and_true.mp h).1,eq_of_beq (DLDS.Compression.SharingFamily.Preservation.and_true.mp h).2⟩
        rw [test]; rfl

theorem recolour_record_word (d : Graph) (selected : Deduction)
    (levels : _root_.DLDS.Flow.UnitLevels d) (positive : 0<selected.COLOUR) (listed : selected∈d.EDGES)
    (colours : PositiveUnique d) (aboveUnique : AboveUnique d selected.START.LEVEL)
    (realized : Realized d) (a : Ancestral) (member : a∈d.PATHS) :
    path a.START a.END (recolourWord d selected a.END a.COLOURS)∈(DLDS.Compression.JointRecolour.graph d selected).PATHS := by
  obtain ⟨w,hw⟩ := DLDS.Compression.JointRecolour.walk_has_image d selected (realized a member)
  have eq := recolour_image_word d selected levels positive listed colours aboveUnique a.END a.COLOURS a.START w hw
  apply List.mem_eraseDups.mpr
  apply List.mem_flatMap.mpr
  exact ⟨a,member,List.mem_map.mpr ⟨w,hw,by rw [eq]⟩⟩

end DLDS.Compression.Ancestry.Uniform
