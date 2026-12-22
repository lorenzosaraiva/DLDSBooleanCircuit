import DLDS.Compression.Driver.Family
import DLDS.Compression.Input.Sharing
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.IntroductionTree

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
namespace DLDS.Compression.Ancestry.Uniform

inductive BodySchema where
  | base
  | function (k : Nat)
  | outer (k : Nat)
  | inner (k : Nat)

def BodySchema.formula : BodySchema→Formula
  | .base => DLDS.Size.SharingFamily.atom 0
  | .function k => DLDS.Size.SharingFamily.function k
  | .outer k => DLDS.Size.SharingFamily.atom (k+1)
  | .inner k => DLDS.Size.SharingFamily.atom k >> DLDS.Size.SharingFamily.atom (k+1)

def BodySchema.inputs : BodySchema→List (Nat×Formula)
  | .base | .function _ => []
  | .outer k => [(1,DLDS.Size.SharingFamily.atom k >> DLDS.Size.SharingFamily.atom (k+1)),
      (3+(DLDS.Size.SharingFamily.body k).nodeCount,DLDS.Size.SharingFamily.atom k)]
  | .inner k => [(1,DLDS.Size.SharingFamily.function k),(2,DLDS.Size.SharingFamily.atom k)]

theorem body_schema_injective : Function.Injective DLDS.Compression.Ancestry.Uniform.BodySchema.formula := by
  intro a b eq
  cases a <;> cases b
  all_goals try rfl
  all_goals simp only [DLDS.Compression.Ancestry.Uniform.BodySchema.formula] at eq
  all_goals try { have h := DLDS.Size.SharingFamily.atom_injective eq; omega }
  all_goals try { cases eq }
  case function.function i j =>
    have h := DLDS.Size.SharingFamily.function_injective eq
    subst j; rfl
  case inner.inner i j =>
    have h := DLDS.Size.SharingFamily.atom_injective (Formula.implication.inj eq).1
    subst j; rfl
  case outer.outer i j =>
    have h := DLDS.Size.SharingFamily.atom_injective eq
    have same : i=j := by omega
    subst j; rfl
  case function.inner i j =>
    have impossible := (Formula.implication.inj eq).2
    cases impossible
  case inner.function i j =>
    have impossible := (Formula.implication.inj eq).2
    cases impossible

def BodyPattern (v : Vertex) (inputs : List Vertex) : Prop :=
  ∃ shape : BodySchema,v.FORMULA=shape.formula ∧
    inputs.map (fun x=>(x.NUMBER,x.FORMULA))=
      shape.inputs.map (fun p=>(v.NUMBER+p.1,p.2))

theorem body_pattern_earlier {a b : Vertex} {xs ys : List Vertex}
    (left : BodyPattern a xs) (right : BodyPattern b ys)
    (formula : a.FORMULA=b.FORMULA) (number : a.NUMBER<b.NUMBER)
    (x : Vertex) (member : x∈ys) : ∃ y∈xs,y.FORMULA=x.FORMULA ∧ y.NUMBER<x.NUMBER := by
  obtain ⟨shape,ha,xa⟩ := left
  obtain ⟨other,hb,yb⟩ := right
  have same : shape=other := body_schema_injective (ha.symm.trans (formula.trans hb))
  subst other
  have descriptor : (x.NUMBER,x.FORMULA)∈shape.inputs.map (fun p=>(b.NUMBER+p.1,p.2)) := by
    rw [← yb]
    exact List.mem_map.mpr ⟨x,member,rfl⟩
  obtain ⟨offset,ho,eq⟩ := List.mem_map.mp descriptor
  have earlier : (a.NUMBER+offset.1,offset.2)∈xs.map (fun x=>(x.NUMBER,x.FORMULA)) := by
    rw [xa]
    exact List.mem_map.mpr ⟨offset,ho,rfl⟩
  obtain ⟨y,hy,fields⟩ := List.mem_map.mp earlier
  refine ⟨y,hy,(congrArg Prod.snd fields).trans (congrArg Prod.snd eq),?_⟩
  have nx : b.NUMBER+offset.1=x.NUMBER := congrArg Prod.fst eq
  have ny : y.NUMBER=a.NUMBER+offset.1 := congrArg Prod.fst fields
  omega

theorem body_pattern (k level next : Nat) (p : Ports (DLDS.Size.SharingFamily.body k)) :
    BodyPattern (placement (DLDS.Size.SharingFamily.body k) level next p)
      (((treeSpec (DLDS.Size.SharingFamily.body k)).rule p).inputs.map
        (fun u=>placement (DLDS.Size.SharingFamily.body k) level next u.port)) := by
  induction k generalizing level next with
  | zero => exact ⟨.base,rfl,rfl⟩
  | succ k ih =>
    cases p with
    | none =>
      refine ⟨.outer k,rfl,?_⟩
      simp [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs,treeSpec,Rule.inputs,placement,placement_root,
        DLDS.Size.SharingFamily.body,encodeNDTreeAt_next,DLDS.NaturalDeduction.Tree.nodeCount,DLDS.NaturalDeduction.Tree.conclusion,
        DLDS.Size.SharingFamily.conclusion,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm]
      exact ⟨by omega,DLDS.Size.SharingFamily.conclusion k⟩
    | some p =>
      cases p with
      | inr p =>
        simpa only [DLDS.Size.SharingFamily.body,treeSpec,inputs_map,List.map_map,Use.map,Function.comp_apply,placement]
          using ih _ _ p
      | inl p =>
        cases p with
        | none =>
          refine ⟨.inner k,rfl,?_⟩
          simp [DLDS.Compression.Ancestry.Uniform.BodySchema.inputs,treeSpec,Rule.inputs,Rule.map,Use.map,placement,placement_root,
            DLDS.Size.SharingFamily.body,encodeNDTreeAt_next,DLDS.NaturalDeduction.Tree.nodeCount,DLDS.NaturalDeduction.Tree.conclusion,
            DLDS.Size.SharingFamily.conclusion,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm]
          exact DLDS.Size.SharingFamily.conclusion k
        | some p =>
          cases p with
          | inl p => exact ⟨.function k,rfl,rfl⟩
          | inr p =>
            simpa only [DLDS.Size.SharingFamily.body,treeSpec,inputs_map,List.map_map,Use.map,Function.comp_apply,placement]
              using ih _ _ p

theorem closure_body_pattern (k : Nat) (context : List Formula) (level next : Nat)
    (p : Ports (closeOver context (DLDS.Size.SharingFamily.body k)))
    (notIntro : introRule ((treeSpec (closeOver context (DLDS.Size.SharingFamily.body k))).rule p)=false) :
    BodyPattern (placement (closeOver context (DLDS.Size.SharingFamily.body k)) level next p)
      (((treeSpec (closeOver context (DLDS.Size.SharingFamily.body k))).rule p).inputs.map
        (fun u=>placement (closeOver context (DLDS.Size.SharingFamily.body k)) level next u.port)) := by
  induction context generalizing level next with
  | nil => exact body_pattern k level next p
  | cons a context ih =>
    cases p with
    | none => cases notIntro
    | some p =>
      have prior : introRule ((treeSpec (closeOver context (DLDS.Size.SharingFamily.body k))).rule p)=false := by
        simpa only [closeOver,treeSpec,introRule_map] using notIntro
      simpa only [closeOver,treeSpec,inputs_map,List.map_map,Use.map,placement,Function.comp_apply]
        using ih (level+1) (next+1) p prior

theorem initial_entry_pattern (k : Nat) (x : Vertex) (q : Production)
    (entry : (x,q)∈(initial k).productionList) (notIntro : introRule q=false) :
    BodyPattern x (q.inputs.map Use.port) := by
  obtain ⟨p,hp,eq⟩ := List.mem_map.mp entry
  have target : placement (DLDS.Size.SharingFamily.tree k) 0 1 p=x := congrArg Prod.fst eq
  have rule : ((treeSpec (DLDS.Size.SharingFamily.tree k)).rule p).map (placement (DLDS.Size.SharingFamily.tree k) 0 1)=q :=
    congrArg Prod.snd eq
  subst x; subst q
  have prior : introRule ((treeSpec (DLDS.Size.SharingFamily.tree k)).rule p)=false := by
    simpa only [introRule_map] using notIntro
  simpa only [inputs_map,List.map_map,Use.map,Function.comp_apply]
    using closure_body_pattern k (DLDS.Size.SharingFamily.body k).dependencies 0 1 p prior

end DLDS.Compression.Ancestry.Uniform
