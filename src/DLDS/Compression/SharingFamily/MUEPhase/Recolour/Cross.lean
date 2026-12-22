import DLDS.Compression.SharingFamily.MUEPhase.Recolour.Words

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

theorem recolour_consume (d : Graph) (selected : Deduction)
    (levels : _root_.DLDS.Flow.UnitLevels d) (positive : 0<selected.COLOUR) (listed : selected∈d.EDGES)
    (colours : PositiveUnique d) (aboveUnique : AboveUnique d selected.START.LEVEL)
    (e : Deduction) (member : e∈d.EDGES) (word tail : ColourPath) (prior : consume e word=some tail) :
    consume (DLDS.Compression.JointRecolour.edgeMap selected e) (recolourWord d selected e.START word)=
      some (recolourWord d selected e.END tail) := by
  cases word with
  | nil =>
    simp only [consume] at prior
    split at prior
    · rename_i zero
      cases Option.some.inj prior
      have changed : (DLDS.Compression.JointRecolour.edgeMap selected e).COLOUR=0 := by
        by_cases eq : e=selected <;> simp [DLDS.Compression.JointRecolour.edgeMap,eq,zero]
      simp [recolourWord,consume,changed]
    · contradiction
  | cons c rest =>
    simp only [consume] at prior
    split at prior
    · rename_i colour
      cases Option.some.inj prior
      subst c
      by_cases above : selected.START.LEVEL<e.START.LEVEL
      · have search := find_edge_above d selected.START.LEVEL aboveUnique e member above
        have different : e≠selected := by intro eq; rw [eq] at above; omega
        simp [recolourWord,above,search,DLDS.Compression.JointRecolour.edgeMap,different,consume]
      · have level := levels e member
        have below : e.END.LEVEL<selected.START.LEVEL := by omega
        rw [recolour_word_below d selected e.END below]
        by_cases same : e=selected
        · subst e
          simp [recolourWord,DLDS.Compression.JointRecolour.edgeMap,consume]
        · have wrong : ¬(e.START=selected.START ∧ e.COLOUR=selected.COLOUR) := by
            rintro ⟨source,colour⟩
            exact same (colours e member selected listed source colour (by omega))
          have test : (e.START==selected.START && e.COLOUR==selected.COLOUR)=false := by
            apply Bool.eq_false_iff.mpr
            intro h
            exact wrong ⟨eq_of_beq (DLDS.Compression.SharingFamily.Preservation.and_true.mp h).1,eq_of_beq (DLDS.Compression.SharingFamily.Preservation.and_true.mp h).2⟩
          simp [recolourWord,above,test,DLDS.Compression.JointRecolour.edgeMap,same,consume]
    · contradiction

theorem recolour_cross (d : Graph) (selected : Deduction)
    (levels : _root_.DLDS.Flow.UnitLevels d) (positive : 0<selected.COLOUR) (listed : selected∈d.EDGES)
    (colours : PositiveUnique d) (aboveUnique : AboveUnique d selected.START.LEVEL)
    (x : Vertex) (u : Use Vertex) (edge : u.edge id x∈d.EDGES)
    (r : _root_.DLDS.Flow.Routes.Route) (tail : ColourPath) (prior : cross u r=some tail) :
    cross (DLDS.Compression.JointRecolour.useMap selected x u) (r.1,recolourWord d selected u.port r.2)=
      some (recolourWord d selected x tail) := by
  unfold cross at prior
  split at prior
  · rename_i guard
    have consumed : consume (u.edge id x) r.2=some tail := prior
    have changed := recolour_consume d selected levels positive listed colours aboveUnique _ edge r.2 tail consumed
    have use := DLDS.Compression.JointRecolour.use_edge selected x u
    have colour := congrArg Deduction.COLOUR use
    change (DLDS.Compression.JointRecolour.useMap selected x u).colour=(DLDS.Compression.JointRecolour.edgeMap selected (u.edge id x)).COLOUR at colour
    have updatedGuard : ((DLDS.Compression.JointRecolour.useMap selected x u).label.isEmpty || depSetEq r.1 (DLDS.Compression.JointRecolour.useMap selected x u).label)=true := by
      unfold DLDS.Compression.JointRecolour.useMap
      split
      · simp
      · exact guard
    simp only [cross,updatedGuard,↓reduceIte]
    simp only [consume] at changed
    rw [←colour] at changed
    simpa only [consume,Use.edge,id_eq] using changed
  · contradiction

theorem empty_cross_colour (u : Use Vertex) (r : _root_.DLDS.Flow.Routes.Route) (tail : ColourPath)
    (prior : cross u r=some tail) (empty : r.2.isEmpty=true) : u.colour=0 := by
  have nil := List.isEmpty_iff.mp empty
  unfold cross at prior
  split at prior
  · simp only [consume,nil] at prior
    split at prior
    · assumption
    · contradiction
  · contradiction

theorem recolour_use_zero (selected : Deduction) (x : Vertex) (u : Use Vertex)
    (zero : u.colour=0) : (DLDS.Compression.JointRecolour.useMap selected x u).colour=0 := by
  unfold DLDS.Compression.JointRecolour.useMap
  split
  · rfl
  · exact zero

end DLDS.Compression.Ancestry.Uniform

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform


end DLDS.Compression.Ancestry.Uniform

end
