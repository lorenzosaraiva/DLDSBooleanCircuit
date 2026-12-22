


set_option linter.unusedSimpArgs false


namespace List
  
  
  
end List


/-- Formulas of the implicational fragment: atoms and implications. -/
inductive Formula where
| atom (SYMBOL : String) : Formula
| implication (ANTECEDENT CONSEQUENT : Formula) : Formula
export Formula (atom implication)
prefix:max "#" => Formula.atom
infixl:66 ">>" => Formula.implication

protected def Formula.lt : Formula → Formula → Prop
| atom left, atom right => compare left right = .lt
| atom _, implication _ _ => True
| implication _ _, atom _ => False
| implication leftAnt leftCon, implication rightAnt rightCon =>
    Formula.lt leftAnt rightAnt ∨
      (leftAnt = rightAnt ∧ Formula.lt leftCon rightCon)

instance : LT Formula where
  lt := Formula.lt

def Formula.repr (FORMULA : Formula) : String :=
    match FORMULA with
    | (atom SYMBOL) => "#" ++ SYMBOL
    | (implication ANTECEDENT CONSEQUENT) => (Formula.repr ANTECEDENT)
                                          ++ ">>"
                                          ++ (Formula.repr CONSEQUENT)
instance : Repr Formula where reprPrec formula _ := Formula.repr formula
structure Vertex where
node :: (NUMBER : Nat)
        (LEVEL : Nat)
        (FORMULA : Formula)
        (HYPOTHESIS : Bool)
        (COLLAPSED : Bool)
        (PAST : List Nat)                                    
deriving Repr
export Vertex (node)
structure Deduction where
edge :: (START : Vertex)
        (END : Vertex)
        (COLOUR : Nat)
        (DEPENDENCY : List Formula)
deriving Repr
export Deduction (edge)
structure Ancestral where
path :: (START : Vertex)
        (END : Vertex)
        (COLOURS : List Nat)
deriving Repr
export Ancestral (path)
/-- A DLDS: its vertices, deduction edges and ancestor edges, as lists. -/
structure Graph where
dlds :: (NODES : List Vertex)
        (EDGES : List Deduction)
        (PATHS : List Ancestral)
deriving Repr
export Graph (dlds)

/-- Decides formula equality by comparing atoms or the two parts of implications and rejecting different constructors. -/
@[inline] def Formula.decEq (FORMULA₁ FORMULA₂ : @& Formula) : Decidable (FORMULA₁ = FORMULA₂) :=
match FORMULA₁, FORMULA₂ with
| (atom SBL₁), (atom SBL₂) => by rewrite [Formula.atom.injEq];
                                 exact String.decEq SBL₁ SBL₂;
| (atom _), (implication _ _) => by exact isFalse (Formula.noConfusion);
| (implication _ _), (atom _) => by exact isFalse (Formula.noConfusion);
| (implication ANT₁ CON₁), (implication ANT₂ CON₂) => by
  rewrite [Formula.implication.injEq];
  have DecANT : Decidable (ANT₁ = ANT₂) := Formula.decEq ANT₁ ANT₂;
  have DecCON : Decidable (CON₁ = CON₂) := Formula.decEq CON₁ CON₂;
  exact @instDecidableAnd (ANT₁ = ANT₂) (CON₁ = CON₂) DecANT DecCON;
@[inline] instance : DecidableEq Formula := Formula.decEq

@[inline] protected def Formula.decLt : (left right : Formula) →
    Decidable (Formula.lt left right)
| atom left, atom right => by
    change Decidable (compare left right = .lt)
    infer_instance
| atom _, implication _ _ => isTrue trivial
| implication _ _, atom _ => isFalse id
| implication leftAnt leftCon, implication rightAnt rightCon =>
    @instDecidableOr (Formula.lt leftAnt rightAnt)
      (leftAnt = rightAnt ∧ Formula.lt leftCon rightCon)
      (Formula.decLt leftAnt rightAnt)
      (@instDecidableAnd (leftAnt = rightAnt)
        (Formula.lt leftCon rightCon) (Formula.decEq leftAnt rightAnt)
        (Formula.decLt leftCon rightCon))

@[inline] instance : DecidableLT Formula := fun left right =>
  Formula.decLt left right


@[inline] def Formula.leB (left right : Formula) : Bool :=
  decide (left < right ∨ left = right)

/-- Sort the set represented by a dependency list under `Formula`'s structural order. Deduplication precedes sorting so set-equal lists have one structural representative even when an input repeats a formula. -/
def _root_.DLDS.Flow.normalizeDep (xs : List Formula) : List Formula :=
  xs.eraseDups.mergeSort Formula.leB

/-- Decides vertex equality by comparing the number, level, formula, hypothesis and collapsed flags, and stored history. -/
@[inline] def Vertex.decEq (NODE₁ NODE₂ : @& Vertex) : Decidable (NODE₁ = NODE₂) :=
match NODE₁, NODE₂ with
| (node NBR₁ LVL₁ FML₁ HPT₁ COL₁ PST₁), (node NBR₂ LVL₂ FML₂ HPT₂ COL₂ PST₂) => by
  rewrite [Vertex.node.injEq];
  have DecNBR : Decidable (NBR₁ = NBR₂) := Nat.decEq NBR₁ NBR₂;
  have DecLVL : Decidable (LVL₁ = LVL₂) := Nat.decEq LVL₁ LVL₂;
  have DecFML : Decidable (FML₁ = FML₂) := Formula.decEq FML₁ FML₂;
  have DecHPT : Decidable (HPT₁ = HPT₂) := Bool.decEq HPT₁ HPT₂;
  have DecCPS : Decidable (COL₁ = COL₂) := Bool.decEq COL₁ COL₂;
  have DecPST : Decidable (PST₁ = PST₂) := List.hasDecEq PST₁ PST₂;
  have DecAND₁ := @instDecidableAnd (COL₁ = COL₂) (PST₁ = PST₂) DecCPS DecPST;
  have DecAND₂ := @instDecidableAnd (HPT₁ = HPT₂) ( COL₁ = COL₂
                                                  ∧ PST₁ = PST₂ ) DecHPT DecAND₁;
  have DecAND₃ := @instDecidableAnd (FML₁ = FML₂) ( HPT₁ = HPT₂
                                                  ∧ COL₁ = COL₂
                                                  ∧ PST₁ = PST₂ ) DecFML DecAND₂;
  have DecAND₄ := @instDecidableAnd (LVL₁ = LVL₂) ( FML₁ = FML₂
                                                  ∧ HPT₁ = HPT₂
                                                  ∧ COL₁ = COL₂
                                                  ∧ PST₁ = PST₂ ) DecLVL DecAND₃;
  exact @instDecidableAnd (NBR₁ = NBR₂) ( LVL₁ = LVL₂
                                        ∧ FML₁ = FML₂
                                        ∧ HPT₁ = HPT₂
                                        ∧ COL₁ = COL₂
                                        ∧ PST₁ = PST₂ ) DecNBR DecAND₄;
@[inline] instance : DecidableEq Vertex := Vertex.decEq
/-- Decides equality of deduction edges by comparing their endpoints, colour and dependency list. -/
@[inline] def Deduction.decEq (EDGE₁ EDGE₂ : @& Deduction) : Decidable (EDGE₁ = EDGE₂) :=
match EDGE₁, EDGE₂ with
| (edge STT₁ END₁ CLR₁ DEP₁), (edge STT₂ END₂ CLR₂ DEP₂) => by
  rewrite [Deduction.edge.injEq];
  have DecSTT : Decidable (STT₁ = STT₂) := Vertex.decEq STT₁ STT₂;
  have DecEND : Decidable (END₁ = END₂) := Vertex.decEq END₁ END₂;
  have DecCLR : Decidable (CLR₁ = CLR₂) := Nat.decEq CLR₁ CLR₂;
  have DecDEP : Decidable (DEP₁ = DEP₂) := List.hasDecEq DEP₁ DEP₂;
  have DecAND₁ := @instDecidableAnd (CLR₁ = CLR₂) (DEP₁ = DEP₂) DecCLR DecDEP;
  have DecAND₂ := @instDecidableAnd (END₁ = END₂) (CLR₁ = CLR₂ ∧ DEP₁ = DEP₂) DecEND DecAND₁;
  exact @instDecidableAnd (STT₁ = STT₂) (END₁ = END₂ ∧ CLR₁ = CLR₂ ∧ DEP₁ = DEP₂) DecSTT DecAND₂;
@[inline] instance : DecidableEq Deduction := Deduction.decEq
/-- Decides equality of ancestral records by comparing their start vertex, end vertex and colour list. -/
@[inline] def Ancestral.decEq (PATH₁ PATH₂ : @& Ancestral) : Decidable (PATH₁ = PATH₂) :=
match PATH₁, PATH₂ with
| (path STT₁ END₁ CLRS₁), (path STT₂ END₂ CLRS₂) => by
  rewrite [Ancestral.path.injEq];
  have DecSTT : Decidable (STT₁ = STT₂) := Vertex.decEq STT₁ STT₂;
  have DecEND : Decidable (END₁ = END₂) := Vertex.decEq END₁ END₂;
  have DecCLRS : Decidable (CLRS₁ = CLRS₂) := List.hasDecEq CLRS₁ CLRS₂;
  have DecAND := @instDecidableAnd (END₁ = END₂) (CLRS₁ = CLRS₂) DecEND DecCLRS;
  exact @instDecidableAnd (STT₁ = STT₂) (END₁ = END₂ ∧ CLRS₁ = CLRS₂) DecSTT DecAND;
@[inline] instance : DecidableEq Ancestral := Ancestral.decEq
/-- Decides graph equality by comparing the vertex lists, deduction lists and ancestral-record lists. -/
@[inline] def Graph.decEq (DLDS₁ DLDS₂ : @& Graph) : Decidable (DLDS₁ = DLDS₂) := by
match DLDS₁, DLDS₂ with
| (dlds NODES₁ EDGES₁ PATHS₁), (dlds NODES₂ EDGES₂ PATHS₂) =>
  rewrite [Graph.dlds.injEq];
  have DecNODES : Decidable (NODES₁ = NODES₂) := List.hasDecEq NODES₁ NODES₂;
  have DecEDGES : Decidable (EDGES₁ = EDGES₂) := List.hasDecEq EDGES₁ EDGES₂;
  have DecPATHS : Decidable (PATHS₁ = PATHS₂) := List.hasDecEq PATHS₁ PATHS₂;
  have DecAND := @instDecidableAnd (EDGES₁ = EDGES₂) (PATHS₁ = PATHS₂) DecEDGES DecPATHS;
  exact @instDecidableAnd (NODES₁ = NODES₂) (EDGES₁ = EDGES₂ ∧ PATHS₁ = PATHS₂) DecNODES DecAND;
@[inline] instance : DecidableEq Graph := Graph.decEq



                                                                                                                                
def Graph.neighborhood.incoming (NODE : Vertex) (DLDS : Graph) : List Deduction :=
    loop NODE DLDS.EDGES
    where loop (NODE : Vertex) (EDGES : List Deduction) : List Deduction :=
          match EDGES with
          | [] => []
          | (EDGE::EDGES) => if   ( EDGE.END = NODE )
                             then ( EDGE :: loop NODE EDGES )
                             else ( loop NODE EDGES )
                                                                                                                                
def Graph.neighborhood.outgoing (NODE : Vertex) (DLDS : Graph) : List Deduction :=
    loop NODE DLDS.EDGES
    where loop (NODE : Vertex) (EDGES : List Deduction) : List Deduction :=
          match EDGES with
          | [] => []
          | (EDGE::EDGES) => if   ( EDGE.START = NODE )
                             then ( EDGE :: loop NODE EDGES )
                             else ( loop NODE EDGES )
                                                                                                                                
                                                                                                                                
                                                                                                                                



 


                                                                                                                            
                                                                                                                            
def _root_.DLDS.Flow.check_dlds (DLDS : Graph) : Prop :=
    ( ∀{NODE₁ NODE₂ : Vertex}, ( NODE₁ ∈ DLDS.NODES ) →
                               ( NODE₂ ∈ DLDS.NODES ) →
      ( ( NODE₁.NUMBER = NODE₂.NUMBER ) ↔ ( NODE₁ = NODE₂ ) ) )
  ∧ ( ∀{EDGE : Deduction}, ( EDGE ∈ DLDS.EDGES ) →
      ( EDGE.START ∈ DLDS.NODES ∧ EDGE.END ∈ DLDS.NODES ) )
  ∧ ( ∀{PATH : Ancestral}, ( PATH ∈ DLDS.PATHS ) →
      ( PATH.START ∈ DLDS.NODES ∧ PATH.END ∈ DLDS.NODES ) )
                                                                                                                            
                                                                                                                           



                                                                                                                                                                               

                                                                                                                                                                               
                                                                                                                                                                               

                                                                                                                                                                               

                                                                                                                                                                               



                                                                                                                                             
                                                                                                                                             
                                                                                                                                             

                                                                                                                                             



                                                                                                                                             
                                                                                                                                             
                                                                                                                                             
                                                                                                                                             





                                                                                                                                             
                                                                                                                                             


                                                                                                    
                                                                                                                                             
                                                                                                                                             


                                                                                                                                             


                                                                                                    
                                                                                                    








                                                                                                    
                                                                                                    



                                                                                                    
                                                                                                    

                                                                                                    




 

                                                                                                    



                                                                                                    
                                                                                                    

                                                                                                    
                                                                                                    














