import DLDS.Compression.SharingFamily.Uniform.MDE.Words
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.Seeds

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

theorem zero_edge_colour (selected e : Deduction) (zero : selected.COLOUR=0) :
    (DLDS.Compression.JointRecolour.edgeMap selected e).COLOUR=e.COLOUR := by
  by_cases eq : e=selected <;> simp [DLDS.Compression.JointRecolour.edgeMap,eq,zero]

theorem zero_image_identity (d : Graph) (selected : Deduction) (zero : selected.COLOUR=0)
    (x : Vertex) (word : ColourPath) (anchor : Vertex) (out : ColourPath)
    (member : out∈DLDS.Compression.JointRecolour.images d selected x word anchor) : out=word := by
  induction word generalizing x out with
  | nil =>
    simp only [DLDS.Compression.JointRecolour.images] at member
    split at member
    · exact List.mem_singleton.mp member
    · contradiction
  | cons c tail ih =>
    simp only [DLDS.Compression.JointRecolour.images,List.mem_flatMap,List.mem_map,List.mem_filter] at member
    obtain ⟨e,⟨he,hc⟩,rest,hr,rfl⟩ := member
    have colour : e.COLOUR=c := by simpa using (DLDS.Compression.SharingFamily.Preservation.and_true.mp hc).2
    simp [zero_edge_colour selected e zero,colour,ih e.END rest hr]

theorem zero_recolour_record (d : Graph) (selected : Deduction) (zero : selected.COLOUR=0)
    (realized : Realized d) (a : Ancestral) :
    a∈(DLDS.Compression.JointRecolour.graph d selected).PATHS ↔ a∈d.PATHS := by
  constructor
  · intro ha
    obtain ⟨prior,ho,hm⟩ := List.mem_flatMap.mp (List.mem_eraseDups.mp ha)
    obtain ⟨w,hw,eq⟩ := List.mem_map.mp hm
    have same := zero_image_identity d selected zero prior.END prior.COLOURS prior.START w hw
    subst w
    have record : path prior.START prior.END prior.COLOURS=prior := by cases prior; rfl
    rw [record] at eq
    exact eq ▸ ho
  · intro ha
    obtain ⟨w,hw⟩ := DLDS.Compression.JointRecolour.walk_has_image d selected (realized a ha)
    have same := zero_image_identity d selected zero a.END a.COLOURS a.START w hw
    subst w
    apply List.mem_eraseDups.mpr
    apply List.mem_flatMap.mpr
    refine ⟨a,ha,List.mem_map.mpr ⟨a.COLOURS,hw,?_⟩⟩
    cases a; rfl

theorem zero_recolour_words (d : Graph) (selected : Deduction) (zero : selected.COLOUR=0)
    (realized : Realized d) (x : Vertex) (w : ColourPath) :
    w∈(addresses (DLDS.Compression.JointRecolour.graph d selected) x).map Seed.word ↔
      w∈(addresses d x).map Seed.word := by
  simp only [address_word_iff,zero_recolour_record d selected zero realized]

theorem recolour_selected (s : State) (chosen : Deduction) (x : Vertex) (q : Production)
    (selected : Selected s.productionList s.graph x q) :
    Selected (DLDS.Compression.JointRecolour.apply s chosen).productionList (DLDS.Compression.JointRecolour.apply s chosen).graph x
      (DLDS.Compression.JointRecolour.production (DLDS.Compression.JointRecolour.graph s.graph chosen) chosen (x,q)) :=
  ⟨List.mem_map.mpr ⟨(x,q),selected.1,rfl⟩,DLDS.Compression.JointRecolour.authorized _ _ _ _ selected.2⟩

theorem zero_use_colour (selected : Deduction) (zero : selected.COLOUR=0) (x : Vertex) (u : Use Vertex) :
    (DLDS.Compression.JointRecolour.useMap selected x u).colour=u.colour := by
  have eq := congrArg Deduction.COLOUR (DLDS.Compression.JointRecolour.use_edge selected x u)
  simpa only [Use.edge,zero_edge_colour selected _ zero] using eq

theorem zero_recolour_cross (selected : Deduction) (zero : selected.COLOUR=0)
    (x : Vertex) (u : Use Vertex) (r : _root_.DLDS.Flow.Routes.Route) (tail : ColourPath)
    (crossed : cross u r=some tail) : cross (DLDS.Compression.JointRecolour.useMap selected x u) r=some tail := by
  by_cases eq : u.edge id x=selected
  · have colour : u.colour=0 := (congrArg Deduction.COLOUR eq).trans zero
    unfold cross at crossed
    split at crossed
    · simpa [DLDS.Compression.JointRecolour.useMap,eq,cross,colour] using crossed
    · contradiction
  · simpa [DLDS.Compression.JointRecolour.useMap,eq] using crossed

theorem zero_recolour_routes (s : State) (chosen : Deduction) (zero : chosen.COLOUR=0)
    (realized : Realized s.graph) (seeds : DerivedAddresses s) :
    ∀fuel x,DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel x ⊆
      DLDS.Flow.SeedFirstProduction.evaluate (DLDS.Compression.JointRecolour.apply s chosen).productionList (DLDS.Compression.JointRecolour.apply s chosen).graph fuel x := by
  intro fuel
  induction fuel with
  | zero => intro x r member; contradiction
  | succ fuel ih =>
    intro x r member
    apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
    cases (DLDS.Flow.local_iff _ _ _ _ _).mp member with
    | hyp selected hs =>
      rename_i ss seed
      have bound := List.all_eq_true.mp (DLDS.Compression.SharingFamily.Preservation.and_true.mp selected.2).2 seed hs
      have updatedMember : seed∈.plain::addresses (DLDS.Compression.JointRecolour.graph s.graph chosen) x := by
        cases seed with
        | plain => simp
        | addressed start word =>
          have record : path start x word∈s.graph.PATHS := by simpa [authorizedB,seedBoundB] using bound
          have moved := (zero_recolour_record s.graph chosen zero realized _).mpr record
          simp only [List.mem_cons]
          right
          exact List.mem_map.mpr ⟨path start x word,List.mem_filter.mpr ⟨moved,by simp⟩,rfl⟩
      exact .hyp (recolour_selected s chosen x _ selected) updatedMember
    | intro selected input crossed word =>
      rename_i a u ss r tail w
      have eq : ss=addresses s.graph x := seeds _ selected.1
      have words := (words_membership_congr _ _ (fun w=>(zero_recolour_words s.graph chosen zero realized x w).symm)
        r.2.isEmpty (u.colour==0) tail w).mp (eq ▸ word)
      exact .intro (recolour_selected s chosen x _ selected) (by simpa using ih _ input)
        (zero_recolour_cross chosen zero x u r tail crossed) (by simpa only [DLDS.Compression.JointRecolour.production,zero_use_colour chosen zero] using words)
    | elim selected major minor cm cn word =>
      rename_i m n ss rm rn tail w
      have eq : ss=addresses s.graph x := seeds _ selected.1
      have words := (words_membership_congr _ _ (fun w=>(zero_recolour_words s.graph chosen zero realized x w).symm)
        (rm.2.isEmpty && rn.2.isEmpty) (m.colour==0 && n.colour==0) tail w).mp (eq ▸ word)
      exact .elim (recolour_selected s chosen x _ selected) (by simpa using ih _ major) (by simpa using ih _ minor)
        (zero_recolour_cross chosen zero x m rm tail cm) (zero_recolour_cross chosen zero x n rn tail cn)
        (by simpa only [DLDS.Compression.JointRecolour.production,zero_use_colour chosen zero] using words)

end DLDS.Compression.Ancestry.Uniform
