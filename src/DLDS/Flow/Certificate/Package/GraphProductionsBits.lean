import DLDS.Flow.Certificate.Package.CompactPackage
import DLDS.Flow.Validity.GraphValidity

 

namespace DLDS.Size
open DLDS.Flow DLDS.Flow.Semantic DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
open DLDS.Encoding.BitCost
set_option maxHeartbeats 2000000

/-- An explicit bound for the bit length of the production list reconstructed from a graph of at most n bits. -/
def productionBitBound (n : Nat) :=
  1 + (n*(1+n+n*n))*(2+(2+3*n+(1+(n+1)*(3+n))))

private theorem entry_seed_length {d : Graph} {v : Vertex} {p : Production} (entry : (v,p) ∈ productions d) :
    v ∈ d.NODES ∧ p.seeds.length ≤ d.PATHS.length+1 := by
  obtain ⟨x,hx,localMem⟩ := List.mem_flatMap.mp (List.mem_eraseDups.mp (List.mem_filter.mp entry).1)
  obtain ⟨rule,hr,eq⟩ := List.mem_map.mp localMem
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj eq
  refine ⟨hx,?_⟩
  have all : (seedsAt d x).length ≤ d.PATHS.length+1 := by
    apply (DLDS.Search.Circuit.eraseDups_length_le _).trans
    simp only [Export.pool,List.length_cons,List.length_map]
    exact Nat.add_le_add_right (List.length_filter_le ..) 1
  rcases List.mem_cons.mp hr with rfl | other
  · exact all
  · obtain ⟨base,_,rfl⟩ := List.mem_map.mp other
    cases base <;> exact (List.length_filter_le ..).trans all

/-- Every stored graph-derived production has a bounded seed list; the table uses at most a polynomial in the graph's own encoded length. -/
theorem productions_bits_le (d : Graph) (n : Nat) (cap : Cost.graph d ≤ n) : Cost.productionList (productions d) ≤ productionBitBound n := by
  have fields := cap
  unfold Cost.graph at fields
  have lens {α : Type} (xs : List α) (f : α → Nat) (positive : ∀ x, 1 ≤ f x) :
      xs.length ≤ Cost.list f xs := (VerifyCost.list_count f positive xs).trans (Nat.le_add_left ..)
  have nv := lens d.NODES Cost.vertex VerifyCost.vertex_positive
  have ne := lens d.EDGES Cost.deduction VerifyCost.deduction_positive
  have np := lens d.PATHS Cost.ancestor CheckerCost.ancestor_positive
  have vc : d.NODES.length ≤ n := by omega
  have ec : d.EDGES.length ≤ n := by omega
  have pc : d.PATHS.length ≤ n := by omega
  have neAt (x : Vertex) : (Graph.neighborhood.incoming x d).length ≤ n := by
    rw [Routes.incoming_eq_filter]
    exact (List.length_filter_le ..).trans ec
  have atLen (x : Vertex) : (entriesAt true d x).length ≤ 1+n+n*n := by
    let ins := Graph.neighborhood.incoming x d
    have i := Export.flat_length_bound ins (DerivedProductions.introductionRules x) 1 (by
      intro e _
      unfold DerivedProductions.introductionRules
      split
      · split <;> simp
      · simp)
    have j := Export.flat_length_bound ins (fun m => ins.map fun z => Rule.elim (DerivedProductions.portOf m) (DerivedProductions.portOf z) ([] : List (Seed Vertex))) n (by
      intro _ _; simpa [ins] using neAt x)
    have l : ins.length ≤ n := neAt x
    have j' := j.trans (Nat.mul_le_mul_right n l)
    unfold entriesAt
    simp only [List.length_map,List.length_cons,List.length_append]
    dsimp only [ins] at i j' l
    omega
  have bound := Export.flat_length_bound d.NODES (entriesAt true d) (1+n+n*n) (fun v _ => atLen v)
  have count : (productions d).length ≤ n*(1+n+n*n) :=
    (List.length_filter_le ..).trans ((DLDS.Search.Circuit.eraseDups_length_le _).trans
      (bound.trans (Nat.mul_le_mul_right _ vc)))
  have entryCap (e : Vertex × Production) (mem : e ∈ productions d) : Cost.entry e ≤ 2+3*n+(1+(n+1)*(3+n)) := by
    rcases e with ⟨v,rule⟩
    obtain ⟨listed,length⟩ := entry_seed_length mem
    have vertex := VerifyCost.member_cost Cost.vertex d.NODES v listed
    have vb : Cost.vertex v ≤ n := by omega
    have sel : ProductionRows.Selected (productions d) d v rule := ⟨mem,productions_authorized _ _ _ mem⟩
    have auth := sel.2
    simp only [authorizedB,Bool.and_eq_true] at auth
    have useBound (u) (hu : u ∈ rule.inputs) : Cost.use u ≤ n := by
      have e := mem_incoming_mem_edges v d (of_decide_eq_true (List.all_eq_true.mp auth.1.2 u hu))
      have h := VerifyCost.member_cost Cost.deduction d.EDGES _ e
      change Cost.vertex u.port+Cost.vertex v+Cost.numeral u.colour+Cost.list Cost.formula u.label ≤ _ at h
      unfold Cost.use
      omega
    have seedBound (s) (hs : s ∈ rule.seeds) : Cost.seed s ≤ 1+n := by
      have a := List.all_eq_true.mp auth.2 s hs
      cases s with
      | plain => simp [Cost.seed]
      | addressed start w =>
        have path : Ancestral.path start v w ∈ d.PATHS := List.contains_iff_mem.mp a
        have h := VerifyCost.member_cost Cost.ancestor d.PATHS _ path
        change Cost.vertex start+Cost.vertex v+Cost.list Cost.numeral w ≤ _ at h
        change 1+Cost.vertex start+Cost.list Cost.numeral w ≤ _
        omega
    have sc := Compact.list_bits_bound rule.seeds Cost.seed (1+n) seedBound
    have sl : rule.seeds.length ≤ n+1 := by omega
    have sb := sc.trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ sl) 1)
    have rhs : 2+(1+n) = 3+n := by omega
    rw [rhs] at sb
    cases rule with
    | hyp ss =>
      change Cost.list Cost.seed ss ≤ _ at sb
      change Cost.vertex v+(1+Cost.list Cost.seed ss) ≤ _
      omega
    | intro a u ss =>
      have ub := useBound u List.mem_cons_self
      have typed : v.FORMULA = a >> u.port.FORMULA := beq_iff_eq.mp auth.1.1
      have f : Cost.formula a ≤ n := by
        unfold Cost.vertex at vb
        rw [typed,Cost.formula] at vb
        omega
      change Cost.list Cost.seed ss ≤ _ at sb
      change Cost.vertex v+(2+Cost.formula a+Cost.use u+Cost.list Cost.seed ss) ≤ _
      omega
    | elim u z ss =>
      have ub := useBound u List.mem_cons_self
      have zb := useBound z (List.mem_cons_of_mem _ List.mem_cons_self)
      change Cost.list Cost.seed ss ≤ _ at sb
      change Cost.vertex v+(2+Cost.use u+Cost.use z+Cost.list Cost.seed ss) ≤ _
      omega
  exact (Compact.list_bits_bound _ Cost.entry _ entryCap).trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ count) 1)

end DLDS.Size
