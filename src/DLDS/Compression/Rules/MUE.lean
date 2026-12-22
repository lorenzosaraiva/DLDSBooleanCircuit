import DLDS.Compression.Rules.MDEPass

 

 


namespace DLDS.Compression.Contraction

inductive Kind where
  | hypothesis | introduction | elimination | extended
  deriving DecidableEq, Repr

def Kind.symbol : Kind → String
  | .hypothesis => "H" | .introduction => "I"
  | .elimination => "E" | .extended => "X"


def ordinary (e : Deduction) : Bool := e.COLOUR == 0 && !e.DEPENDENCY.isEmpty

def freshKind (d : Graph) (v : Vertex) : Option Kind :=
  if v.COLLAPSED then none else
    let ins := _root_.DLDS.Compression.MixedEliminationContraction.incoming d v
    if !(ins.all ordinary) then none else
    match ins with
    | [] => if v.HYPOTHESIS then some .hypothesis else none
    | [p] =>
        if v.HYPOTHESIS then none else
          match v.FORMULA with
          | .implication _ beta =>
              if p.START.FORMULA == beta then some .introduction else none
          | _ => none
    | [p, q] =>
        if !v.HYPOTHESIS &&
            (p.START.FORMULA == .implication q.START.FORMULA v.FORMULA ||
             q.START.FORMULA == .implication p.START.FORMULA v.FORMULA) then
          some .elimination else none
    | _ => none

def nextColour (es : List Deduction) : Nat :=
  es.foldl (fun n e => max n e.COLOUR) 0 + 1

structure Plan where
  leftKind : Kind
  rightKind : Kind
  ruleType : Nat
  edgeCase : Bool
  leftColour : Nat
  rightColour : Nat
  leftOutgoing : List Deduction
  rightOutgoing : Deduction
  deriving Repr

def Plan.ruleName (p : Plan) : String :=
  "R" ++ (if p.ruleType < 2 then "" else if p.edgeCase then "e" else "v") ++
    toString p.ruleType ++ p.leftKind.symbol ++ p.rightKind.symbol

/-- Checks an ordinary outgoing deduction to a listed vertex one level below, and distinct listed incoming sources one level above the centre. -/
def attachedFresh (d : Graph) (v : Vertex) (out : Deduction) : Bool :=
  ordinary out && d.NODES.contains out.END && out.END.LEVEL + 1 == v.LEVEL &&
    (_root_.DLDS.Compression.MixedEliminationContraction.incoming d v).all (fun e => d.NODES.contains e.START &&
      e.START.LEVEL == v.LEVEL + 1 && e.START != v) &&
    ((_root_.DLDS.Compression.MixedEliminationContraction.incoming d v).map Deduction.START).eraseDups.length == (_root_.DLDS.Compression.MixedEliminationContraction.incoming d v).length

def plan (d : Graph) (u v : Vertex) : Except String Plan := do
  if !(u != v && u.LEVEL == v.LEVEL && 0 < u.LEVEL && u.FORMULA == v.FORMULA) then
    .error "not a distinct equal-formula pair at a positive level"
  else do
    let some rk := freshKind d v | .error "right incidence is not a fresh H/I/E template"
    let lk ← if u.COLLAPSED then pure Kind.extended else
      match freshKind d u with
      | some k => pure k
      | none => .error "left incidence is not a fresh H/I/E template"
    let [ro] := _root_.DLDS.Compression.MixedEliminationContraction.outgoing d v | .error "fresh right node does not have one outgoing use"
    if !attachedFresh d v ro then .error "fresh right incidence or ordinary label unsupported"
    else do
      if rk == .hypothesis && ro.DEPENDENCY != [v.FORMULA] then
        .error "fresh hypothesis label is not its singleton"
      else do
        let lo := _root_.DLDS.Compression.MixedEliminationContraction.outgoing d u
        if lo.isEmpty then .error "left node has no outgoing use" else do
          if !(lo.all fun e => d.NODES.contains e.END && e.END.LEVEL + 1 == u.LEVEL) then
            .error "left outgoing endpoint or level unsupported"
          else do
            if !u.COLLAPSED then
              match lo with
              | [e] =>
                  if !attachedFresh d u e then .error "fresh left incidence or ordinary label unsupported"
                  else if lk == .hypothesis && e.DEPENDENCY != [u.FORMULA] then
                    .error "fresh hypothesis label is not its singleton"
                  else pure ()
              | _ => .error "fresh left node does not have one outgoing use"
            else pure ()
            let ua := _root_.DLDS.Compression.MixedEliminationContraction.arriving d u
            let va := _root_.DLDS.Compression.MixedEliminationContraction.arriving d v
            if (lk == .hypothesis && rk == .hypothesis && (!ua.isEmpty || !va.isEmpty)) ||
                (u.COLLAPSED && u.HYPOTHESIS && (_root_.DLDS.Compression.MixedEliminationContraction.incoming d u).isEmpty &&
                  rk == .hypothesis && !va.isEmpty) then
              .error "deferred to registered MDE phase"
            else do
              let context := !ua.isEmpty || !va.isEmpty
              let typ := if u.COLLAPSED then (if context then 3 else 1)
                else if context then 2 else 0
              let common := lo.all fun e => e.END == ro.END
              let separate := lo.all fun e => e.END != ro.END
              if !common && !separate then .error "partial overlap with an X consumer fan has no registered diagram"
              else if common && typ < 2 then .error "common consumer without type-II/III ancestry context"
              else if common && lo.length != 1 then .error "e template requires one retained outgoing connection"
              else do
                if lk != .extended && lk != .hypothesis &&
                    !(ua.all fun a => a.COLOURS.head? == some 0) then
                  .error "fresh derived left arrival has no leading zero"
                else if rk != .hypothesis && !(va.all fun a => a.COLOURS.head? == some 0) then
                  .error "fresh derived right arrival has no leading zero"
                else if typ == 3 && !common && rk == .hypothesis &&
                    !(va.all fun a => a.COLOURS.head? == some 0) then
                  .error "type-III-v fresh H arrival has no leading zero"
                else
                  let lc := if lk == .hypothesis || lk == .extended then 0 else 1
                  let rc := if rk == .hypothesis && typ != 3 then 0
                    else if u.COLLAPSED then nextColour lo
                    else if lc == 0 then 1 else lc + 1
                  pure ⟨lk, rk, typ, common, lc, rc, lo, ro⟩

def replacement (u v : Vertex) : Vertex :=
  node u.NUMBER u.LEVEL u.FORMULA (u.HYPOTHESIS || v.HYPOTHESIS) true
    (u.PAST ++ v.NUMBER :: v.PAST)


def mapAncestor (u v fresh : Vertex) (a : Ancestral) : Ancestral :=
  path (_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint u v fresh a.START) (_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint u v fresh a.END) a.COLOURS

/-- Computes one side’s ancestral records from its kind, arrivals, incoming deductions, rule type and channel. An extended side contributes no records. -/
def sideAncestry (d : Graph) (x : Vertex) (kind : Kind) (out : Deduction)
    (k typ : Nat) (isEdge : Bool) : List Ancestral :=
  if kind == .extended then [] else
    let prior := _root_.DLDS.Compression.MixedEliminationContraction.arriving d x
    if kind == .hypothesis then
      prior.map fun a => path a.START x
        (if typ == 3 && !isEdge then k :: a.COLOURS.tail else a.COLOURS)
    else if prior.isEmpty then
      (_root_.DLDS.Compression.MixedEliminationContraction.incoming d x).map fun e => path out.END e.START [0, k]
    else
      prior.flatMap fun a => (_root_.DLDS.Compression.MixedEliminationContraction.incoming d x).map fun e =>
        path a.START e.START (if isEdge then 0 :: a.COLOURS else 0 :: k :: a.COLOURS.tail)

/-- Replaces the two vertices by their common representative, builds the outgoing uses selected by the plan, and combines retained ancestry with ancestry from both sides. It maps endpoints and removes duplicate deductions and records. -/
def rewrite (d : Graph) (u v : Vertex) (p : Plan) : Graph :=
  let fresh := replacement u v
  let left := p.leftOutgoing.headD p.rightOutgoing
  let retained := d.EDGES.filter fun e => e.START != u && e.START != v
  let uses := if p.edgeCase then [edge fresh left.END 0 []] else
    (p.leftOutgoing.map fun e => edge fresh e.END
      (if p.leftKind == .extended then e.COLOUR else p.leftColour) e.DEPENDENCY) ++
      [edge fresh p.rightOutgoing.END p.rightColour p.rightOutgoing.DEPENDENCY]
  let keptPaths := d.PATHS.filter fun a =>
    (a.END != v) && (p.leftKind == .extended || a.END != u)
  let updatedPaths := sideAncestry d u p.leftKind left p.leftColour p.ruleType p.edgeCase ++
    sideAncestry d v p.rightKind p.rightOutgoing p.rightColour p.ruleType p.edgeCase
  dlds ((d.NODES.filter fun x => x != v).map fun x => if x == u then fresh else x)
    (((retained ++ uses).map (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v fresh)).eraseDups)
    (((keptPaths ++ updatedPaths).map (mapAncestor u v fresh)).eraseDups)


end DLDS.Compression.Contraction
