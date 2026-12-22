import DLDS.Flow.FactoredCertificate.Rows
import DLDS.Flow.Routes.Route.Algebra

namespace DLDS.Flow.FactoredCertificate
@[simp] theorem pair_mem_product {a : α} {b : β} {l : List α} {r : List β} :
    (a,b) ∈ l.product r ↔ a ∈ l ∧ b ∈ r := List.mem_product

open Routes ProductionFlow
variable {ι : Type}

private def allowed (u : Use ι) (d : Dep) := u.label.isEmpty || depSetEq d u.label

private def residual (u : Use ι) (p : ColourPath) :=
  consume (edge (node 0 0 (#"") false false []) (node 0 0 (#"") false false []) u.colour u.label) p

private theorem cross_some (u : Use ι) (d : Dep) (p t : ColourPath) :
    cross u (d,p) = some t ↔ allowed u d = true ∧ residual u p = some t := by
  unfold cross allowed residual
  split <;> simp_all

/-- Label selection and colour consumption operate on different factors of a block. -/
def crossed (u : Use ι) (b : Block) : Block :=
  ⟨b.dependencies.filter (allowed u), b.paths.filterMap (residual u)⟩

private theorem mem_crossed (u : Use ι) (b : Block) (d : Dep) (w : ColourPath) :
    (d,w) ∈ (crossed u b).routes ↔ ∃ p, (d,p) ∈ b.routes ∧ cross u (d,p) = some w := by
  simp only [crossed,Block.routes,pair_mem_product,List.mem_filter,List.mem_filterMap,cross_some]
  grind

def hypotheses (f : Formula) (seeds : List (Seed ι)) : Row :=
  [⟨[normalizeDep [f]], seeds.map Seed.word⟩]

def introduction (a : Formula) (u : Use ι) (seeds : List (Seed ι)) (bs : Row) : Row :=
  bs.map fun b =>
    let c := crossed u b
    ⟨c.dependencies.map (fun d => depRemove d a),
      c.paths.flatMap (fun w => continuations (u.colour == 0) w seeds)⟩

def elimination (major minor : Use ι) (seeds : List (Seed ι)) (left right : Row) : Row :=
  left.flatMap fun b => right.map fun e =>
    let m := crossed major b
    let n := crossed minor e
    ⟨(n.dependencies.product m.dependencies).map (fun (x,y) => mergeDependencies x y),
      (m.paths.filter (fun w => n.paths.contains w)).flatMap
        (fun w => continuations (major.colour == 0 && minor.colour == 0) w seeds)⟩

theorem hypotheses_commute (f : Formula) (seeds : List (Seed ι)) (q : Route) :
    q ∈ expandRow (hypotheses f seeds) ↔ q ∈ seeds.map (fun s => (normalizeDep [f],s.word)) := by
  rcases q with ⟨d,p⟩
  simp [hypotheses,expandRow,Block.routes,List.mem_map]
  grind

private theorem intro_mem (a : Formula) (u : Use ι) (s : List (Seed ι)) (bs : Row) (q : Route) :
    q ∈ expandRow (introduction a u s bs) ↔
    ∃ r ∈ expandRow bs, ∃ t, cross u r = some t ∧
      q.1 = depRemove r.1 a ∧ q.2 ∈ continuations (u.colour == 0) t s := by
  rcases q with ⟨d,w⟩
  simp only [expandRow,introduction,List.flatMap_map,List.mem_flatMap,Function.comp_apply,
    Block.routes,pair_mem_product,List.mem_map,Prod.exists]
  constructor
  · rintro ⟨b,hb,⟨x,hx,rfl⟩,t,ht,hw⟩
    obtain ⟨p,hp,hc⟩ := (mem_crossed u b x t).mp (List.mem_product.mpr ⟨hx,ht⟩)
    exact ⟨x,p,⟨b,hb,List.mem_product.mp hp⟩,t,hc,rfl,hw⟩
  · rintro ⟨x,p,⟨b,hb,hx,hp⟩,t,hc,rfl,hw⟩
    obtain ⟨hd,ht⟩ := List.mem_product.mp ((mem_crossed u b x t).mpr ⟨p,List.mem_product.mpr ⟨hx,hp⟩,hc⟩)
    exact ⟨b,hb,⟨x,hd,rfl⟩,t,ht,hw⟩

private theorem elim_mem (u v : Use ι) (s : List (Seed ι)) (left right : Row) (q : Route) :
    q ∈ expandRow (elimination u v s left right) ↔
    ∃ x ∈ expandRow left, ∃ y ∈ expandRow right, ∃ t,
      cross u x = some t ∧ cross v y = some t ∧ q.1 = mergeDependencies y.1 x.1 ∧
      q.2 ∈ continuations (u.colour == 0 && v.colour == 0) t s := by
  rcases q with ⟨d,w⟩
  simp only [expandRow,elimination,List.flatMap_assoc,List.flatMap_map,Function.comp_apply,List.mem_flatMap,List.mem_map,Prod.exists,
    Block.routes,pair_mem_product,List.mem_filter,List.contains_iff_mem,Prod.mk.injEq]
  constructor
  · rintro ⟨l,hl,r,hr,⟨y,x,⟨hy,hx⟩,rfl⟩,t,⟨hl',hr'⟩,hw⟩
    obtain ⟨p,hp,hu⟩ := (mem_crossed u l x t).mp (List.mem_product.mpr ⟨hx,hl'⟩)
    obtain ⟨z,hz,hv⟩ := (mem_crossed v r y t).mp (List.mem_product.mpr ⟨hy,hr'⟩)
    exact ⟨x,p,⟨l,hl,List.mem_product.mp hp⟩,y,z,⟨r,hr,List.mem_product.mp hz⟩,t,hu,hv,rfl,hw⟩
  · rintro ⟨x,p,⟨l,hl,hx,hp⟩,y,z,⟨r,hr,hy,hz⟩,t,hu,hv,rfl,hw⟩
    obtain ⟨ld,lp⟩ := List.mem_product.mp ((mem_crossed u l x t).mpr ⟨p,List.mem_product.mpr ⟨hx,hp⟩,hu⟩)
    obtain ⟨rd,rp⟩ := List.mem_product.mp ((mem_crossed v r y t).mpr ⟨z,List.mem_product.mpr ⟨hy,hz⟩,hv⟩)
    exact ⟨l,hl,r,hr,⟨y,x,⟨rd,ld⟩,rfl⟩,t,⟨lp,rp⟩,hw⟩

def produce (prior : Vertex → Row) (v : Vertex) : ProductionRows.Production → Row
  | .hyp ss => hypotheses v.FORMULA ss
  | .intro a u ss => introduction a u ss (prior u.port)
  | .elim u w ss => elimination u w ss (prior u.port) (prior w.port)

theorem hypothesis_step (v : Vertex) (prior : Vertex → Row) (ss : List (Seed Vertex)) (q : Route) :
    q ∈ expandRow (produce prior v (.hyp ss)) ↔ q ∈ ProductionFlow.step
      (ProductionRows.spec (.hyp ss)) (expandRow ∘ prior) v := hypotheses_commute .. 

theorem introduction_step (v : Vertex) (prior : Vertex → Row) (a : Formula) (u : Use Vertex)
    (ss : List (Seed Vertex)) (q : Route) :
    q ∈ expandRow (produce prior v (.intro a u ss)) ↔ q ∈ ProductionFlow.step
      (ProductionRows.spec (.intro a u ss)) (expandRow ∘ prior) v := by
  rw [produce,intro_mem]
  simp only [ProductionFlow.step, ProductionRows.spec, Function.comp_apply, List.mem_flatMap]
  apply exists_congr
  intro r
  apply and_congr_right
  intro _
  cases h : cross u r <;> simp [List.mem_map,Prod.ext_iff] <;> grind

theorem elimination_step (v : Vertex) (prior : Vertex → Row) (u w : Use Vertex)
    (ss : List (Seed Vertex)) (q : Route) :
    q ∈ expandRow (produce prior v (.elim u w ss)) ↔ q ∈ ProductionFlow.step
      (ProductionRows.spec (.elim u w ss)) (expandRow ∘ prior) v := by
  rw [produce,elim_mem]
  simp only [ProductionFlow.step, ProductionRows.spec, Function.comp_apply, List.mem_flatMap]
  apply exists_congr
  intro x
  apply and_congr_right
  intro _
  apply exists_congr
  intro y
  apply and_congr_right
  intro _
  cases hx : cross u x <;> cases hy : cross w y <;> simp [List.mem_map,Prod.ext_iff] <;> (try split_ifs) <;> (try simp_all) <;> grind

def producedRow (xs : ProductionRows.ProductionEntries) (g : Graph) (prior : Vertex → Row) (v : Vertex) : Row :=
  xs.flatMap fun (atVertex,r) =>
    if atVertex == v && ProductionRows.authorizedB g v r then produce prior v r else []

theorem producedRow_membership (xs : ProductionRows.ProductionEntries) (g : Graph) (prior : Vertex → Row)
    (v : Vertex) (q : Route) : q ∈ expandRow (producedRow xs g prior v) ↔
      q ∈ ProductionRows.step xs g (expandRow ∘ prior) v := by
  have h (r : ProductionRows.Production) :
      q ∈ expandRow (produce prior v r) ↔ q ∈ ProductionFlow.step
        (ProductionRows.spec r) (expandRow ∘ prior) v := by
    cases r with
    | hyp ss => exact hypothesis_step .. 
    | intro a u ss => exact introduction_step ..
    | elim u w ss => exact elimination_step ..
  change q ∈ expandRow (xs.flatMap _) ↔ q ∈ (xs.flatMap _).eraseDups
  rw [List.mem_eraseDups]
  induction xs with
  | nil => simp [expandRow]
  | cons e es ih =>
    rcases e with ⟨x,r⟩
    by_cases hv : x = v <;> by_cases ha : ProductionRows.authorizedB g v r = true <;>
      simp [expandRow,List.flatMap_append,ProductionRows.contribution,hv,ha] at ih ⊢ <;> first | exact ih | simpa [expandRow] using or_congr (h r) ih
end DLDS.Flow.FactoredCertificate
