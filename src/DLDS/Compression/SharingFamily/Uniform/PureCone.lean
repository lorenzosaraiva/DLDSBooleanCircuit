import DLDS.Compression.SharingFamily.Uniform.Endpoint
import DLDS.Compression.SharingFamily.Uniform.Frontier

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

theorem chain_trans {d x y z} (first : DLDS.Compression.Fan.Chain d x y) (second : DLDS.Compression.Fan.Chain d y z) : DLDS.Compression.Fan.Chain d x z := by
  induction first with
  | refl => exact second
  | step e member rest ih => exact .step e member (ih second)

theorem chain_last {d x y} (chain : DLDS.Compression.Fan.Chain d x y) :
    x=y ∨ ∃ e∈d.EDGES,e.END=y ∧ DLDS.Compression.Fan.Chain d x e.START := by
  induction chain with
  | refl => exact Or.inl rfl
  | step e member rest ih =>
    rcases ih with eq|⟨g,hg,endEq,front⟩
    · exact Or.inr ⟨e,member,eq,.refl e.START⟩
    · exact Or.inr ⟨g,hg,endEq,.step e member front⟩

theorem chain_first {d x y} (chain : DLDS.Compression.Fan.Chain d x y) :
    x=y ∨ ∃ e∈d.EDGES,e.START=x ∧ DLDS.Compression.Fan.Chain d e.END y := by
  cases chain with
  | refl => exact Or.inl rfl
  | step e member rest => exact Or.inr ⟨e,member,rfl,rest⟩

theorem chain_levels {d x y} (levels : _root_.DLDS.Flow.UnitLevels d) (chain : DLDS.Compression.Fan.Chain d x y) :
    y.LEVEL≤x.LEVEL ∧ (x.LEVEL=y.LEVEL → x=y) := by
  induction chain with
  | refl => exact ⟨Nat.le_refl _,fun _=>rfl⟩
  | step e member rest ih =>
    have level := levels e member
    constructor
    · omega
    · intro eq; omega

theorem chain_listed {d x y} (attached : DLDS.Compression.SimpleFusion.Attached d) (listed : y∈d.NODES)
    (chain : DLDS.Compression.Fan.Chain d x y) : x∈d.NODES := by
  cases chain with
  | refl => exact listed
  | step e member rest => exact (attached e member).1

theorem cone_chain (d : Graph) (n : Nat) (x v : Vertex) (member : x∈DLDS.Compression.Fan.cone d n v) : DLDS.Compression.Fan.Chain d x v := by
  induction n generalizing x v with
  | zero => cases List.mem_singleton.mp member; exact .refl _
  | succ n ih =>
    simp only [DLDS.Compression.Fan.cone,List.mem_eraseDups,List.mem_cons,List.mem_flatMap] at member
    rcases member with rfl|⟨e,he,hx⟩
    · exact .refl _
    · have prior := mem_incoming_mem_edges v d he
      have endEq := mem_incoming_end_eq v d he
      have last : DLDS.Compression.Fan.Chain d e.START v := by simpa only [endEq] using DLDS.Compression.Fan.Chain.step e prior (.refl e.END)
      exact chain_trans (ih x e.START hx) last

theorem chain_mem_cone (d : Graph) (levels : _root_.DLDS.Flow.UnitLevels d) (attached : DLDS.Compression.SimpleFusion.Attached d)
    (n : Nat) (v : Vertex) (listed : v∈d.NODES) (bound : countAbove d v<n)
    (x : Vertex) (chain : DLDS.Compression.Fan.Chain d x v) : x∈DLDS.Compression.Fan.cone d n v := by
  induction n generalizing v x with
  | zero => omega
  | succ n ih =>
    rcases chain_last chain with rfl|⟨e,he,endEq,front⟩
    · exact DLDS.Compression.Fan.cone_self d (n+1) _
    · have startListed := (attached e he).1
      have level : e.START.LEVEL=v.LEVEL+1 := by simpa only [endEq] using levels e he
      have smaller := countAbove_lt_of_level_succ d startListed level
      have inside := ih e.START startListed (by omega) x front
      have incoming : e∈Graph.neighborhood.incoming v d := by rw [incoming_eq_filter]; simp [he,endEq]
      simp only [DLDS.Compression.Fan.cone,List.mem_eraseDups,List.mem_cons,List.mem_flatMap]
      exact Or.inr ⟨e,incoming,inside⟩

theorem fresh_cone_no_record {d v} (levels : _root_.DLDS.Flow.UnitLevels d) (attached : DLDS.Compression.SimpleFusion.Attached d)
    (ports : FreshPorts d) (origins : RecordOrigins d) (fresh : v.COLLAPSED=false)
    (above : ∀x∈d.NODES,v.LEVEL<x.LEVEL → x.COLLAPSED=false)
    (a : Ancestral) (member : a∈d.PATHS) (chain : DLDS.Compression.Fan.Chain d a.END v) : a.END=v := by
  rcases chain_first chain with eq|⟨e,he,start,rest⟩
  · exact eq
  ·
    have tail := chain_levels levels rest
    have level := levels e he
    have sourceFresh := above e.START (attached e he).1 (by omega)
    have endFresh : e.END.COLLAPSED=false := by
      by_cases eq : e.END.LEVEL=v.LEVEL
      · rw [tail.2 eq]; exact fresh
      · exact above e.END (attached e he).2 (by omega)
    rcases origins a member with flag|⟨g,hg,gstart,flag⟩
    · rw [←start,sourceFresh] at flag; contradiction
    · have eq := (ports e.START (attached e he).1 sourceFresh).2 e he g hg rfl (gstart.trans start.symm)
      rw [←eq,endFresh] at flag
      contradiction

theorem pure_cone_of_geometry (s : State) (v : Vertex) (listed : v∈s.graph.NODES)
    (levels : _root_.DLDS.Flow.UnitLevels s.graph) (attached : DLDS.Compression.SimpleFusion.Attached s.graph)
    (ports : FreshPorts s.graph) (origins : RecordOrigins s.graph) (fresh : v.COLLAPSED=false)
    (above : ∀x∈s.graph.NODES,v.LEVEL<x.LEVEL → x.COLLAPSED=false) : DLDS.Compression.Fan.pureConeB s v=true := by
  apply DLDS.Compression.SharingFamily.Preservation.and_true.mpr
  constructor
  · apply List.all_eq_true.mpr
    intro x hx
    have chain := cone_chain s.graph s.graph.NODES.length x v hx
    have level := (chain_levels levels chain).1
    apply List.all_eq_true.mpr
    intro e he
    have prior := mem_incoming_mem_edges x s.graph he
    have endEq := mem_incoming_end_eq x s.graph he
    have edgeLevel : e.START.LEVEL=x.LEVEL+1 := by simpa only [endEq] using levels e prior
    have sourceFresh := above e.START (attached e prior).1 (by omega)
    have colour := ((ports e.START (attached e prior).1 sourceFresh).1 e prior rfl).1
    have path : DLDS.Compression.Fan.Chain s.graph e.START v := .step e prior (by simpa only [endEq] using chain)
    have inside := chain_mem_cone s.graph levels attached s.graph.NODES.length v listed (countAbove_lt_length s.graph listed) e.START path
    simp [inside,colour]
  · apply List.all_eq_true.mpr
    intro a ha
    by_cases eq : a.END=v
    · simp [eq]
    · have outside : a.END∉DLDS.Compression.Fan.cone s.graph s.graph.NODES.length v := by
        intro inside
        exact eq (fresh_cone_no_record levels attached ports origins fresh above a ha (cone_chain _ _ _ _ inside))
      simp [eq,outside]

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_pure_cone {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (member : (u,v)∈pending .mue s.graph) : DLDS.Compression.Fan.pureConeB s v=true := by
  have frame := trace_frame trace (initial_frame k)
  have pair := pending_pair .mue s.graph u v member
  have raw : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES := (List.mem_filter.mp (List.mem_mergeSort.mp member)).1
  have fresh := (trace_selection trace (initial_frame k) (initial_selection k).1 (initial_selection k).2).1 u v raw
  apply pure_cone_of_geometry s v pair.2.1 frame.levels frame.incidence.attached
    (mue_trace_ports trace (initial_ports k)) (mue_trace_origins trace (initial_origins k)) fresh
  intro x hx above
  exact mue_above_fresh trace u v member x hx (by rw [pair.2.2.2.1]; exact above)

end DLDS.Compression.Ancestry.AncestrySchedule
