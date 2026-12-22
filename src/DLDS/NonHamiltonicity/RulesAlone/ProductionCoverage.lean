import DLDS.NonHamiltonicity.RulesAlone.Incidence

/-!
Local incidence and formula information select the productions of a covered graph. The basic
seeds remain available, and each successful action of the rules supplies a cover.
-/

namespace DLDS.NonHamiltonicity.RulesAlone.EdgeMapProof
open Compression Compression.HorizontalCompressionInput Compression.CoherentQuotient
open Flow Flow.Semantic Flow.Routes Flow.ProductionFlow Flow.ProductionRows Flow.DerivedProductions
open private saturated saturated_selected derivedSeeds from DLDS.Flow.Validity.ProductionRoutes

variable {g h : Graph} {f : Vertex → Vertex} {x : Vertex} {a : Formula}
  {u z : Use Vertex} {p : Production} {ps : ProductionEntries}

def restartSeeds (g : Graph) (x : Vertex) := (seedsAt g x).filter (· != .plain)

theorem selHyp (hx : x ∈ g.NODES) (mark : x.HYPOTHESIS = true) :
    ProductionRows.Selected (productions g) g x (.hyp (seedsAt g x)) := by
  apply saturated_selected (tb := [(x,.hyp [])]) (p := .hyp []) hx
  exact ⟨List.mem_cons_self,by simp [authorizedB,typedB,mark,Rule.inputs,Rule.seeds]⟩

theorem selIntro (hx : x ∈ g.NODES) (eq : x.FORMULA = a >> u.port.FORMULA)
    (e : u.edge id x ∈ g.EDGES) :
    ProductionRows.Selected (productions g) g x (.intro a u (restartSeeds g x)) := by
  apply saturated_selected (tb := [(x,.intro a u [])]) (p := .intro a u []) hx
  have inc : u.edge id x ∈ Graph.neighborhood.incoming x g := by
    rw [incoming_eq_filter]; exact List.mem_filter.mpr ⟨e,decide_eq_true rfl⟩
  exact ⟨List.mem_cons_self,by simp [authorizedB,typedB,eq,Rule.inputs,Rule.seeds,inc]⟩

theorem selElim (hx : x ∈ g.NODES) (eq : u.port.FORMULA = z.port.FORMULA >> x.FORMULA)
    (e : u.edge id x ∈ g.EDGES) (b : z.edge id x ∈ g.EDGES) :
    ProductionRows.Selected (productions g) g x (.elim u z (restartSeeds g x)) := by
  apply saturated_selected (tb := [(x,.elim u z [])]) (p := .elim u z []) hx
  have inc : u.edge id x ∈ Graph.neighborhood.incoming x g := by
    rw [incoming_eq_filter]; exact List.mem_filter.mpr ⟨e,decide_eq_true rfl⟩
  have inc' : z.edge id x ∈ Graph.neighborhood.incoming x g := by
    rw [incoming_eq_filter]; exact List.mem_filter.mpr ⟨b,decide_eq_true rfl⟩
  exact ⟨List.mem_cons_self,by simp [authorizedB,typedB,eq,Rule.inputs,Rule.seeds,inc,inc']⟩

theorem typing (s : ProductionRows.Selected ps g x p) : typedB x p = true :=
  (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp s.2).1).1

theorem incomingOf (s : ProductionRows.Selected ps g x p) (hu : u ∈ p.inputs) :
    u.edge id x ∈ g.EDGES := by
  have inc := of_decide_eq_true (List.all_eq_true.mp
    (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp s.2).1).2 u hu)
  rw [incoming_eq_filter] at inc
  exact (List.mem_filter.mp inc).1

theorem Cover.use (c : Cover g h f) (e : u.edge id x ∈ g.EDGES) :
    ∃ w : Use Vertex, w.edge id (f x) ∈ h.EDGES ∧ w.port = f u.port ∧
      (w.label = [] ∨ w.label = u.label) := by
  obtain ⟨b,hb,⟨src,tgt⟩,label⟩ := c.forth _ e
  change b.END = f x at tgt
  exact ⟨portOf b,by rw [←tgt]; exact hb,src,label⟩

theorem Cover.attached (c : Cover g h f) (wf : WellFormed g) :
    ∀ b ∈ h.EDGES, b.START ∈ h.NODES ∧ b.END ∈ h.NODES := by
  intro b hb
  obtain ⟨e,he,s,t⟩ := c.back _ hb
  obtain ⟨l,r⟩ := domain_endpoints _ wf _ he
  rw [s,t]; exact ⟨c.nodes _ l,c.nodes _ r⟩

theorem Cover.presented (c : Cover g h f) (wf : WellFormed g)
    (src : Presented g (productions g)) : Presented h (productions h) := by
  intro b hb
  obtain ⟨e,he,matchE⟩ := c.back _ hb
  obtain ⟨v,p,hp,u,hu,rfl⟩ := src e he
  have s : ProductionRows.Selected (productions g) g v p := ⟨hp,productions_authorized _ _ _ hp⟩
  have ty := typing s
  have dest : b.END = f v := matchE.2
  have srcEq : b.START = f u.port := matchE.1
  have bform : (portOf b).port.FORMULA = u.port.FORMULA := by
    change b.START.FORMULA = _; rw [srcEq,c.form]
  have hv := (c.attached wf _ hb).2
  have eb : (portOf b).edge id b.END ∈ h.EDGES := hb
  cases p with
  | hyp ss => simp [Rule.inputs] at hu
  | intro a m ss =>
    have eq : u = m := by simpa [Rule.inputs] using hu
    subst u
    have ok : b.END.FORMULA = a >> (portOf b).port.FORMULA := by
      rw [bform,dest,c.form]; exact beq_iff_eq.mp ty
    exact ⟨_,_,(selIntro hv ok eb).1,_,List.mem_cons_self,rfl⟩
  | elim m n ss =>
    have form : m.port.FORMULA = n.port.FORMULA >> v.FORMULA := beq_iff_eq.mp ty
    simp only [Rule.inputs,List.mem_cons,List.not_mem_nil,or_false] at hu
    rcases hu with rfl|rfl
    · obtain ⟨w,hw,sw,_⟩ := c.use (incomingOf s (u:=n) (by simp [Rule.inputs]))
      rw [← dest] at hw
      have ok : (portOf b).port.FORMULA = w.port.FORMULA >> b.END.FORMULA := by
        rw [bform,sw,dest,c.form,c.form]; exact form
      exact ⟨_,_,(selElim hv ok eb hw).1,_,List.mem_cons_self,rfl⟩
    · obtain ⟨w,hw,sw,_⟩ := c.use (incomingOf s (u:=m) (by simp [Rule.inputs]))
      rw [← dest] at hw
      have ok : w.port.FORMULA = (portOf b).port.FORMULA >> b.END.FORMULA := by
        rw [bform,sw,dest,c.form,c.form]; exact form
      exact ⟨_,_,(selElim hv ok hw eb).1,_,List.mem_cons_of_mem _ List.mem_cons_self,rfl⟩

theorem Cover.formed (c : Cover g h f) (wf : WellFormed g)
    (src : Presented g (productions g)) : WellFormed h := by
  refine domain_of_presented h (productions h) ?_ (c.attached wf) (c.presented wf src)
    (fun ⟨v,p⟩ hp => productions_authorized _ v p hp)
  intro b hb
  obtain ⟨e,he,s,t⟩ := c.back _ hb
  rw [s,t,c.level,c.level]; exact domain_levels _ wf _ he

end DLDS.NonHamiltonicity.RulesAlone.EdgeMapProof

namespace DLDS.NonHamiltonicity.RulesAlone.EdgeMapProof
open Compression Compression.HorizontalCompressionInput Compression.CoherentQuotient
open Flow Flow.Routes Flow.ProductionFlow Flow.ProductionRows

variable {g h : Graph} {f : Vertex → Vertex} {x : Vertex}
  {u : Use Vertex} {p : Production} {r : Route} {n : Nat} {tail : ColourPath}

theorem plain (g : Graph) (v : Vertex) : Seed.plain ∈ seedsAt g v :=
  List.mem_eraseDups.mpr (Export.pool_mem _ _ _ rfl)

theorem fresh {s : Seed Vertex} (hs : s ∈ seedsAt g x) :
    s.word ∈ continuations true [] (restartSeeds g x) := by
  cases s with
  | plain => exact List.mem_cons_self
  | addressed v w =>
    exact List.mem_cons_of_mem _ (List.mem_map.mpr ⟨_,List.mem_filter.mpr ⟨hs,rfl⟩,rfl⟩)

theorem terminal (wf : WellFormed h) (level : x.LEVEL = 0) :
    (Graph.neighborhood.outgoing x h).isEmpty = true := by
  rw [List.isEmpty_iff,outgoing_eq_filter,List.filter_eq_nil_iff]
  intro e he sel
  have eq : e.START = x := of_decide_eq_true sel
  have rise := domain_levels _ wf _ he
  rw [eq,level] at rise
  omega

end DLDS.NonHamiltonicity.RulesAlone.EdgeMapProof

namespace DLDS.NonHamiltonicity.RulesAlone.EdgeMapProof
open Compression Compression.Fusion Compression.SharingFamily

variable {s z : State} {u v : Vertex} {ph : Phase} {name : String} {a : Adaptive.Action s}

def ImageOf (s z : State) : Prop := ∃ f, Cover s.graph z.graph f

theorem next_image (pair : Pair s.graph u v) (h : Ancestry.AncestrySchedule.next ph s u v = some (name,z)) :
    ImageOf s z := by
  cases ph with
  | mue =>
    simp only [Ancestry.AncestrySchedule.next] at h
    split at h
    · rename_i p hp
      split at h
      · cases h; exact ⟨_,deduction_cover pair (ordinary hp)⟩
      · contradiction
    · cases j : joint s u v with
      | none => simp [j] at h
      | some out =>
        simp only [j,Option.map_some,Option.some.injEq,Prod.mk.injEq] at h
        rcases h with ⟨rfl,rfl⟩
        exact ⟨_,joint_cover pair j⟩
  | mde =>
    obtain ⟨l,r,model⟩ := Ancestry.Existence.next_model s u v name z h
    rw [model.1]
    exact ⟨_,mde_cover pair l r⟩

theorem scheduled (pair : Pair s.graph u v) (h : Ancestry.AncestrySchedule.action ph s u v = some a) :
    ImageOf s a.next := by
  unfold Ancestry.AncestrySchedule.action at h
  cases j : Ancestry.AncestrySchedule.next ph s u v with
  | none => simp [j] at h
  | some out =>
    rcases out with ⟨key,z⟩
    simp only [j,Bind.bind,Option.bind] at h
    split at h
    · cases h; exact next_image pair j
    · contradiction

theorem guarded (pair : Pair s.graph u v) (h : GuardedContraction.action ph s u v = some a) :
    ImageOf s a.next := by
  cases ph with
  | mde => exact scheduled pair h
  | mue =>
    cases hp : Contraction.plan s.graph u v with
    | error msg =>
      simp only [GuardedContraction.action,hp] at h
      exact scheduled pair h
    | ok p =>
      simp only [GuardedContraction.action,hp] at h
      split at h
      · exact scheduled pair h
      · split at h
        · cases h; exact ⟨_,deduction_cover pair (ordinary hp)⟩
        · contradiction

theorem withEmpty (pair : Pair s.graph u v) (h : EmptyRoute.action ph s u v = some a) :
    ImageOf s a.next := by
  cases k : GuardedContraction.action ph s u v with
  | some b =>
    simp only [EmptyRoute.action,k] at h
    cases h; exact guarded pair k
  | none => cases ph with
    | mde => simp [EmptyRoute.action,k] at h
    | mue =>
      cases q : EmptyRoute.plan s.graph u v with
      | error msg => simp [EmptyRoute.action,k,q] at h
      | ok p =>
        simp only [EmptyRoute.action,k,q] at h
        split at h
        · cases h; exact ⟨_,deduction_cover pair (marked q)⟩
        · contradiction

theorem image (pair : Pair s.graph u v) (h : rulesStep ph s u v = .ok a) : ImageOf s a.next := by
  obtain normal|distinct := rules_origin h
  · exact withEmpty pair normal
  · obtain ⟨p,hp,eq⟩ := ContractionScan.separate_writer distinct
    rw [eq]
    exact ⟨_,deduction_cover pair (separate pair.ne hp)⟩

end DLDS.NonHamiltonicity.RulesAlone.EdgeMapProof
