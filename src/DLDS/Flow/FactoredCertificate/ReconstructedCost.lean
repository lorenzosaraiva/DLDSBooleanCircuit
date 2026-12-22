import DLDS.Flow.FactoredCertificate.Encoding
import DLDS.Flow.Certificate.Package.GraphProductionsBits

set_option maxHeartbeats 4000000
set_option maxRecDepth 6000

namespace DLDS.Flow.FactoredCertificate
open Routes ProductionFlow DLDS.Encoding.BitCost DLDS.Size.CheckerCost DLDS.Size.VerifyCost
open private cross_value from DLDS.Flow.FactoredCertificate.Cost

private def allowance (n : Nat) := 1000000000000*(n+1)^8
private theorem enlarge (n : Nat) : n ≤ allowance n := by unfold allowance; ring_nf; omega

private structure BlockFits (b : Block) (k : Nat) : Prop where
  deps : b.dependencies.length ≤ k
  paths : b.paths.length ≤ k
  dep : ∀ d ∈ b.dependencies, dependencyBits d ≤ k
  word : ∀ p ∈ b.paths, wordBits p ≤ k

private structure RowFits (bs : Row) (k : Nat) : Prop where
  count : bs.length ≤ k
  entry : ∀ b ∈ bs, BlockFits b k

private theorem BlockFits.weaken {b i j} (h : BlockFits b i) (le : i ≤ j) : BlockFits b j :=
  ⟨h.deps.trans le,h.paths.trans le,fun x m => (h.dep x m).trans le,fun x m => (h.word x m).trans le⟩
private theorem RowFits.weaken {bs i j} (h : RowFits bs i) (le : i ≤ j) : RowFits bs j :=
  ⟨h.count.trans le,fun b mem => (h.entry b mem).weaken le⟩

private theorem count_bits {w : α → Nat} (positive : ∀ x,1 ≤ w x) (xs : List α) :
    xs.length ≤ Cost.list w xs := by
  have h := list_count w positive xs
  unfold Cost.list; omega

private theorem list_positive (w : α → Nat) (xs : List α) : 1 ≤ Cost.list w xs := by
  unfold Cost.list Cost.numeral; omega

private theorem fits_bits (bs : Row) : RowFits bs (Cost.list blockBits bs) := by
  have pos (b : Block) : 1 ≤ blockBits b := by
    have := list_positive dependencyBits b.dependencies; unfold blockBits; omega
  refine ⟨count_bits pos _,fun b hb => ?_⟩
  have h := member_cost blockBits bs b hb
  change Cost.list dependencyBits b.dependencies + Cost.list wordBits b.paths ≤ Cost.list blockBits bs at h
  have d := count_bits (list_positive Cost.formula) b.dependencies
  have p := count_bits (list_positive Cost.numeral) b.paths
  change b.dependencies.length ≤ Cost.list dependencyBits b.dependencies at d
  change b.paths.length ≤ Cost.list wordBits b.paths at p
  exact ⟨by omega,by omega,fun x hx => (member_cost dependencyBits _ _ hx).trans (by omega),
    fun y hy => (member_cost wordBits _ _ hy).trans (by omega)⟩

private theorem on_lookup (v : Vertex) (rs : List (Vertex × Row)) (k : Nat)
    (vk : Cost.vertex v ≤ k) (keys : ∀ e ∈ rs, Cost.vertex e.1 ≤ k)
    (rows : ∀ e ∈ rs, RowFits e.2 k) :
    RowFits (rowLookupRun v rs).1 k ∧ (rowLookupRun v rs).2 ≤ 8+rs.length*(16+64*k) := by
  induction rs with
  | nil => exact ⟨⟨Nat.zero_le _,by simp [rowLookupRun]⟩,by simp [rowLookupRun]⟩
  | cons e es ih =>
    obtain ⟨x,r⟩ := e
    obtain ⟨tail,cost⟩ := ih (fun e h => keys e (by simp [h])) (fun e h => rows e (by simp [h]))
    have c := vertex_bound x v
    have xk := keys (x,r) List.mem_cons_self
    change Cost.vertex x ≤ k at xk
    simp only [rowLookupRun,List.length_cons]
    split
    · exact ⟨rows (x,r) List.mem_cons_self,by dsimp; rw [Nat.succ_mul]; omega⟩
    · exact ⟨tail,by dsimp; rw [Nat.succ_mul]; omega⟩

private theorem lookup_bounds (f : Stored) (v : Vertex) (k : Nat)
    (vk : Cost.vertex v ≤ k) (fk : encodedLength f ≤ k) :
    RowFits (rowLookupRun v f.rows).1 k ∧ (rowLookupRun v f.rows).2 ≤ 8+k*(16+64*k) := by
  rw [stored_length] at fk
  have member (e) (h : e ∈ f.rows) := member_cost keyedRowBits _ _ h
  have pos (e : Vertex × Row) : 1 ≤ keyedRowBits e := by
    have h := list_positive blockBits e.2
    unfold keyedRowBits; omega
  obtain ⟨fits,c⟩ := on_lookup v f.rows k vk (fun e h => by
    have z := member e h; change Cost.vertex e.1 + Cost.list blockBits e.2 ≤ Cost.list keyedRowBits f.rows at z; omega)
    (fun e h => (fits_bits e.2).weaken (by have z := member e h; change Cost.vertex e.1 + Cost.list blockBits e.2 ≤ Cost.list keyedRowBits f.rows at z; omega))
  exact ⟨fits,c.trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ (by
    have len := count_bits pos f.rows; omega)) _)⟩

private theorem paths_comparison {p q : ColourPath} {k : Nat} (hp : wordBits p ≤ k) (hq : wordBits q ≤ k) :
    (naturalsRun p q).2 ≤ 16*(1+2*k) := by
  have h := naturals_bound p q
  unfold wordBits Cost.list at hp hq; omega

private theorem crossing_data (u : Use Vertex) (b : Block) (k : Nat)
    (fits : BlockFits b k) : BlockFits (crossBlockRun u b).1 k := by
  rw [cross_value]
  refine ⟨(List.length_filter_le ..).trans fits.deps,(List.length_filterMap_le ..).trans fits.paths,
    fun d hd => fits.dep d (List.mem_filter.mp hd).1,?_⟩
  intro w hw
  obtain ⟨p,hp,eq⟩ := List.mem_filterMap.mp hw
  have prior := fits.word p hp
  apply (literal_sublist Cost.numeral (xs:=w) (ys:=p) ?_).trans prior
  cases p with
  | nil =>
    change (if u.colour=0 then some [] else none) = some w at eq
    split at eq <;> simp_all
  | cons a as =>
    change (if u.colour=a then some as else none) = some w at eq
    split at eq <;> simp_all

private theorem crossing_work (u : Use Vertex) (b : Block) (k : Nat)
    (uk : Cost.use u ≤ k) (bs : BlockFits b k) :
    (crossBlockRun u b).2 ≤ allowance k := by
  let test := fun d => if u.label.isEmpty then (true,8) else setGuardRun d u.label
  let consumeAt := fun p => let z := consumeRun u.colour p; (z.1.toList,8+z.2)
  have col : Cost.numeral u.colour ≤ k := by unfold Cost.use at uk; omega
  have lab : dependencyBits u.label ≤ k := by unfold dependencyBits; unfold Cost.use at uk; omega
  have c := filter_bound test b.dependencies (160*(1+2*k)^3+8) (by
    intro d mem; dsimp [test]; split
    · omega
    · apply (setGuard_bound ..).trans; apply Nat.le_trans _ (Nat.le_add_right _ _)
      have dh := bs.dep d mem
      change 160*(1+dependencyBits d+dependencyBits u.label)^3 ≤ _
      apply Nat.mul_le_mul_left
      apply Nat.pow_le_pow_left
      omega)
  have p := flatMap_bound consumeAt b.paths (24+16*k) 1 (by
    intro word mem; have z := consume_bound u.colour word k col (bs.word word mem)
    dsimp [consumeAt]; omega) (by intro word mem; dsimp [consumeAt]; cases (consumeRun u.colour word).1 <;> simp)
  change 8+(filterRun test b.dependencies).2+(flatMapRun consumeAt b.paths).2 ≤ allowance k
  have dc := bs.deps; have pc := bs.paths
  calc
    _ ≤ 8+(k*((160*(1+2*k)^3+8)+8)+8)+(k*((24+16*k)+8*1+8)+8) := by
      gcongr
      · exact c.trans (by gcongr)
      · exact p.trans (by gcongr)
    _ ≤ _ := by unfold allowance; ring_nf; omega

private theorem collect_words (d : Dep) (right : Row) (k : Nat) (dk : dependencyBits d ≤ k) (rows : RowFits right k) :
    let run := flatMapRun (fun b : Block =>
      let m := anyRun (formulasRun d) b.dependencies
      (if m.1 then b.paths else [],8+m.2)) right
    run.2 ≤ k*(16+(k*(8+40*(1+2*k))+8)+8*k)+8 ∧
    run.1.length ≤ k*k ∧ ∀ p ∈ run.1,wordBits p ≤ k := by
  let f := fun (b : Block) => let m := anyRun (formulasRun d) b.dependencies
    (if m.1 then b.paths else [],8+m.2)
  have cost (b) (hb : b∈right) : (f b).2 ≤ 8+(k*(8+40*(1+2*k))+8) := by
    have bd := rows.entry b hb
    apply Nat.add_le_add_left
    apply (any_bound _ _ (40*(1+2*k)) ?_).trans
    · gcongr; exact bd.deps
    · intro x hx
      apply (formulas_bound ..).trans
      have := bd.dep x hx
      change 40*(1+dependencyBits d+dependencyBits x) ≤ _
      omega
  have len (b) (hb : b∈right) : (f b).1.length ≤ k := by
    dsimp [f]; split <;> simp [*,(rows.entry b hb).paths]
  have mem (b) (hb : b∈right) (p) (hp : p∈(f b).1) : wordBits p ≤ k := by
    dsimp [f] at hp; split at hp
    · exact (rows.entry b hb).word p hp
    · contradiction
  change (flatMapRun f right).2 ≤ _ ∧ _ ∧ _
  refine ⟨(flatMap_bound f right _ _ cost len).trans ?_,?_,?_⟩
  · have b := rows.count
    have h := Nat.mul_le_mul_right ((8+(k*(8+40*(1+2*k))+8))+8*k+8) b
    convert Nat.add_le_add_right h 8 using 1 <;> ring
  · rw [flatMap_result]
    exact (ProductionRows.Export.flat_length_bound _ _ k len).trans (Nat.mul_le_mul_right _ rows.count)
  · rw [flatMap_result]; intro p hp
    obtain ⟨b,hb,hp⟩ := List.mem_flatMap.mp hp
    exact mem b hb p hp

private theorem inclusion_work (l r : Row) (k : Nat) (lk : RowFits l k) (rk : RowFits r k) :
    (inclusionRun l r).2 ≤ allowance k := by
  let collect := k*(16+(k*(8+40*(1+2*k))+8)+8*k)+8
  let compare := k*k*(8+16*(1+2*k))+8
  let paths := k*(8+compare)+8
  let deps := k*(8+(8+collect+paths))+8
  unfold inclusionRun
  apply (all_bound _ _ deps ?_).trans
  · calc
      _ ≤ k*(8+deps)+8 := by gcongr; exact lk.count
      _ ≤ allowance k := by dsimp [deps,paths,compare,collect,allowance]; ring_nf; omega
  · intro b hb; have bs := lk.entry b hb
    apply (all_bound _ _ (8+collect+paths) ?_).trans
    · dsimp [deps]; gcongr; exact bs.deps
    · intro d hd
      have wr := collect_words d r k (bs.dep d hd) rk
      dsimp only at wr ⊢
      apply Nat.add_le_add (Nat.add_le_add_left wr.1 _)
      apply (all_bound _ _ compare ?_).trans
      · dsimp [paths]; gcongr; exact bs.paths
      · intro p hp
        apply (any_bound _ _ (16*(1+2*k)) (fun q hq => paths_comparison (bs.word p hp) (wr.2.2 q hq))).trans
        dsimp [compare]; gcongr; exact wr.2.1

private theorem closure_work (r : Row) (k : Nat) (h : RowFits r k) :
    (rootClosedRun r).2 ≤ allowance k := by
  have live : (rootLiveRun r).2 ≤ k*(8+8)+8 := by
    apply (any_bound _ _ 8 (fun _ _ => Nat.le_refl 8)).trans
    gcongr; exact h.count
  unfold rootClosedRun; dsimp only; split
  · have B : ∀ b∈r, ((if b.dependencies.isEmpty || b.paths.isEmpty then (true,8) else
        let ds := allRun (fun d => (d.isEmpty,8)) b.dependencies
        if ds.1 then let ps := allRun (fun p => (p.isEmpty,8)) b.paths
                     (ps.1,16+ds.2+ps.2)
        else (false,16+ds.2)) : Bool × Nat).2 ≤ 32+32*k := by
      intro b hb; have bs := h.entry b hb
      have dd := all_bound (fun d : Dep => (d.isEmpty,8)) b.dependencies 8 (fun _ _ => by rfl)
      have pp := all_bound (fun p : ColourPath => (p.isEmpty,8)) b.paths 8 (fun _ _ => by rfl)
      have := bs.deps; have := bs.paths
      split
      · dsimp only; omega
      · dsimp only; split <;> dsimp only <;> omega
    have total := all_bound _ r (32+32*k) B
    calc
      _ ≤ 8+(k*16+8)+(k*(8+(32+32*k))+8) := by
        dsimp only; gcongr; exact total.trans (by gcongr; exact h.count)
      _ ≤ _ := by unfold allowance; ring_nf; omega
  · dsimp only
    apply (Nat.add_le_add_left live _).trans
    unfold allowance; ring_nf; omega

private theorem coefficients (k : Nat) :
    k+1 ≤ allowance k ∧ k*(k+1) ≤ allowance k ∧ k*k ≤ allowance k ∧ 6*k+1 ≤ allowance k := by
  refine ⟨?_,?_,?_,?_⟩ <;> unfold allowance <;> ring_nf <;> omega

private theorem seedword {s : Seed Vertex} {k} (hk : 1 ≤ k) (h : Cost.seed s ≤ k) :
    wordBits s.word ≤ k := by
  cases s with
  | plain => exact hk
  | addressed v w => dsimp [Seed.word,Cost.seed,wordBits] at *; omega

private theorem continuation_data (z : Bool) (p : ColourPath) (ss : List (Seed Vertex)) (k : Nat)
    (hp : wordBits p ≤ k) (sn : ss.length ≤ k) (sb : ∀ s ∈ ss, Cost.seed s ≤ k) :
    (Costed.wordsRun false false z p ss).1.length ≤ k+1 ∧
    ∀ word ∈ (Costed.wordsRun false false z p ss).1, wordBits word ≤ k := by
  rw [Costed.words_result]
  refine ⟨(DLDS.Size.VerifyCost.words_length false z p ss).trans (by omega),?_⟩
  exact words_payload false z p ss k hp sb

private theorem expand_words (z : Bool) (ps : List ColourPath) (ss : List (Seed Vertex))
    (k : Nat) (pc : ps.length ≤ k) (pk : ∀ p∈ps,wordBits p ≤ k)
    (sn : ss.length ≤ k) (sb : ∀ s∈ss,Cost.seed s ≤ k) :
    let run := flatMapRun (fun p => Costed.wordsRun false false z p ss) ps
    run.2 ≤ k*(64*(k+1)+8*(k+1)+8)+8 ∧ run.1.length ≤ k*(k+1) ∧
    ∀ p ∈ run.1,wordBits p ≤ k := by
  let f := fun p => Costed.wordsRun false false z p ss
  have count (p) (hp : p∈ps) := continuation_data z p ss k (pk p hp) sn sb
  change (flatMapRun f ps).2 ≤ _ ∧ _ ∧ _
  refine ⟨(flatMap_bound f ps (64*(k+1)) (k+1) ?_ (fun p hp => (count p hp).1)).trans ?_,?_,?_⟩
  · intro p hp; apply (Costed.words_bound ..).trans; gcongr
  · gcongr
  · rw [flatMap_result]; exact (ProductionRows.Export.flat_length_bound ps _ _ (fun p hp => (count p hp).1)).trans (by gcongr)
  · rw [flatMap_result]; intro p hp; obtain ⟨q,hq,hp⟩ := List.mem_flatMap.mp hp
    exact (count q hq).2 p hp

private theorem intro_bounds (a : Formula) (u : Use Vertex) (ss : List (Seed Vertex)) (b : Block)
    (k : Nat) (ak : Cost.formula a ≤ k) (uk : Cost.use u ≤ k) (bs : BlockFits b k)
    (sn : ss.length ≤ k) (sb : ∀ s∈ss,Cost.seed s ≤ k) :
    BlockFits (introduceBlockRun a u ss b).1 (allowance k) ∧
      (introduceBlockRun a u ss b).2 ≤ allowance (allowance k) := by
  let c := crossBlockRun u b
  let ds := mapRun (fun d => removeRun d a) c.1.dependencies
  let z := natRun u.colour 0
  let ps := flatMapRun (fun p => Costed.wordsRun false false z.1 p ss) c.1.paths
  have ch := crossing_data u b k bs
  have cc := crossing_work u b k uk bs
  have wr := expand_words z.1 c.1.paths ss k ch.paths ch.word sn sb
  have dd := map_bound (fun d => removeRun d a) c.1.dependencies
    (16+k*(64*k+16)+normalBudget k) (fun d hd => remove_bound d a k (ch.dep d hd) ak)
  have cn : Cost.numeral u.colour ≤ k := by unfold Cost.use at uk; omega
  have zc : z.2 ≤ 16+8*k := by simp [z,natRun]; unfold Cost.numeral at cn; omega
  change BlockFits ⟨ds.1,ps.1⟩ (allowance k) ∧ 8+c.2+ds.2+z.2+ps.2 ≤ _
  constructor
  · refine ⟨?_,wr.2.1.trans (coefficients k).2.1,?_,fun p hp => (wr.2.2 p hp).trans (enlarge k)⟩
    · dsimp [ds]; rw [map_result,List.length_map]; exact ch.deps.trans (enlarge k)
    · intro d hd; change d∈(mapRun _ _).1 at hd; rw [map_result] at hd
      obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hd
      rw [remove_result]; exact (remove_size ..).trans ((ch.dep x hx).trans (enlarge k))
  · have dcost : ds.2 ≤ allowance k := by
      apply dd.trans
      calc
        _ ≤ k*((16+k*(64*k+16)+normalBudget k)+8)+8 := by gcongr; exact ch.deps
        _ ≤ _ := by unfold allowance normalBudget; ring_nf; omega
    have pcost : ps.2 ≤ allowance k := wr.1.trans (by unfold allowance; ring_nf; omega)
    have zlim : 16+8*k ≤ allowance k := by unfold allowance; ring_nf; omega
    have h (x : Nat) : 8+x+x+x+x ≤ allowance x := by unfold allowance; ring_nf; omega
    have hc : c.2 ≤ allowance k := cc
    exact (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add_left hc _) dcost)
      (zc.trans zlim)) pcost).trans (h _)

private theorem elim_bounds (u v : Use Vertex) (ss : List (Seed Vertex)) (l r : Block)
    (k : Nat) (uk : Cost.use u ≤ k) (vk : Cost.use v ≤ k) (left : BlockFits l k)
    (right : BlockFits r k) (sn : ss.length ≤ k) (sb : ∀ s∈ss,Cost.seed s ≤ k) :
    BlockFits (eliminateBlocksRun u v ss l r).1 (allowance k) ∧
      (eliminateBlocksRun u v ss l r).2 ≤ allowance (allowance k) := by
  let a := crossBlockRun u l
  let b := crossBlockRun v r
  let ds := flatMapRun (fun x => mapRun (combinedRoutesRun x) a.1.dependencies) b.1.dependencies
  let look := fun p => anyRun (naturalsRun p) b.1.paths
  let cm := filterRun look a.1.paths
  let z := natRun u.colour 0
  let w := natRun v.colour 0
  let ps := flatMapRun (fun p => Costed.wordsRun false false (z.1 && w.1) p ss) cm.1
  have A := crossing_data u l k left
  have B := crossing_data v r k right
  have cmp (p) (hp : p∈a.1.paths) : (look p).2 ≤ k*(8+16*(1+2*k))+8 := by
    apply (any_bound _ _ (16*(1+2*k)) (fun q hq => paths_comparison (A.word p hp) (B.word q hq))).trans
    gcongr; exact B.paths
  have cmem : ∀ p∈cm.1,wordBits p ≤ k := by
    intro p hp; change p∈(filterRun look a.1.paths).1 at hp; rw [filter_result] at hp
    exact A.word p (List.mem_filter.mp hp).1
  have cn : cm.1.length ≤ k := by
    change (filterRun _ _).1.length ≤ k; rw [filter_result]; exact (List.length_filter_le ..).trans A.paths
  have wr := expand_words (z.1 && w.1) cm.1 ss k cn cmem sn sb
  let elem := 8+8*k+normalBudget (6*k+1)
  have inner (x) (hx : x∈b.1.dependencies) :
      (mapRun (combinedRoutesRun x) a.1.dependencies).2 ≤ k*(elem+8)+8 := by
    apply (map_bound _ _ elem (fun y hy => combinedRoutes_bound x y k (B.dep x hx) (A.dep y hy))).trans
    gcongr; exact A.deps
  have il (x : Dep) : (mapRun (combinedRoutesRun x) a.1.dependencies).1.length ≤ k := by
    rw [map_result,List.length_map]; exact A.deps
  have dc : ds.2 ≤ allowance k := by
    apply (flatMap_bound _ _ _ k inner (fun x _ => il x)).trans
    calc
      _ ≤ k*((k*(elem+8)+8)+8*k+8)+8 := by gcongr; exact B.deps
      _ ≤ _ := by dsimp [elem,normalBudget,allowance]; ring_nf; omega
  have dsz : ds.1.length ≤ k*k := by
    dsimp [ds]; rw [flatMap_result]
    exact (ProductionRows.Export.flat_length_bound _ _ k (fun x _ => il x)).trans (by gcongr; exact B.deps)
  have dmem (d) (hd : d∈ds.1) : dependencyBits d ≤ 6*k+1 := by
    dsimp [ds] at hd; rw [flatMap_result] at hd
    obtain ⟨x,hx,hd⟩ := List.mem_flatMap.mp hd
    rw [map_result] at hd; obtain ⟨y,hy,rfl⟩ := List.mem_map.mp hd
    rw [combinedRoutes_result]
    apply (combinedRoutes_size ..).trans
    change 3*(dependencyBits x+dependencyBits y)+1 ≤ _
    have := A.dep y hy; have := B.dep x hx; omega
  have cc : cm.2 ≤ allowance k := by
    apply (filter_bound _ _ _ cmp).trans
    calc
      _ ≤ k*((k*(8+16*(1+2*k))+8)+8)+8 := by gcongr; exact A.paths
      _ ≤ _ := by unfold allowance; ring_nf; omega
  have nz (x : Use Vertex) (xk : Cost.use x ≤ k) : (natRun x.colour 0).2 ≤ allowance k := by
    have h : Cost.numeral x.colour ≤ k := by unfold Cost.use at xk; omega
    have hi : (natRun x.colour 0).2 ≤ 16+8*k := by simp [natRun]; unfold Cost.numeral at h; omega
    exact hi.trans (by unfold allowance; ring_nf; omega)
  change BlockFits ⟨ds.1,ps.1⟩ (allowance k) ∧ 16+a.2+b.2+ds.2+cm.2+z.2+w.2+ps.2 ≤ _
  refine ⟨⟨dsz.trans (coefficients k).2.2.1,wr.2.1.trans (coefficients k).2.1,
    fun d hd => (dmem d hd).trans (coefficients k).2.2.2,fun p hp => (wr.2.2 p hp).trans (enlarge k)⟩,?_⟩
  have ac : a.2 ≤ allowance k := crossing_work u l k uk left
  have bc : b.2 ≤ allowance k := crossing_work v r k vk right
  have wc : w.2 ≤ allowance k := nz _ vk
  have zc : z.2 ≤ allowance k := nz _ uk
  have pc : ps.2 ≤ allowance k := wr.1.trans (by unfold allowance; ring_nf; omega)
  have bound (x : Nat) : 16+7*x ≤ allowance x := by unfold allowance; ring_nf; omega
  exact (show 16+a.2+b.2+ds.2+cm.2+z.2+w.2+ps.2 ≤ 16+7*allowance k by omega).trans (bound _)

private def productionWork (k : Nat) := allowance (allowance (allowance k))

private theorem seed_count {ss : List (Seed Vertex)} (k : Nat) (bound : Cost.list Cost.seed ss ≤ k) :
    ss.length ≤ k ∧ ∀ s∈ss, Cost.seed s ≤ k := by
  refine ⟨(count_bits ?_ ss).trans bound,fun s hs => (member_cost _ _ _ hs).trans bound⟩
  intro s; cases s <;> simp [Cost.seed] <;> omega

private theorem production_work (f : Stored) (v : Vertex) (prod : ProductionRows.Production) (k : Nat)
    (positive : 1 ≤ k) (fk : encodedLength f ≤ k) (vk : Cost.vertex v ≤ k) (rk : Cost.rule prod ≤ k) :
    RowFits (produceRun f v prod).1 (productionWork k) ∧ (produceRun f v prod).2 ≤ productionWork k := by
  let big := allowance (allowance k)
  have kb : k ≤ big := (enlarge k).trans (enlarge _)
  have eb : allowance k ≤ big := enlarge _
  have final : big ≤ productionWork k := enlarge _
  cases prod with
  | hyp ss =>
    change 1+Cost.list Cost.seed ss ≤ k at rk
    obtain ⟨sn,sb⟩ := seed_count k (by omega : Cost.list Cost.seed ss ≤ k)
    have fv : Cost.formula v.FORMULA ≤ k := by unfold Cost.vertex at vk; omega
    have single : dependencyBits [v.FORMULA] ≤ k+3 := by simpa [dependencyBits,Cost.list,Cost.numeral] using (show 3+Cost.formula v.FORMULA ≤ k+3 by omega)
    have payload : dependencyBits (normalizeRun [v.FORMULA]).1 ≤ k+3 := by
      rw [normalize_result]; exact (normalize_size _).trans single
    have dc := normalize_bound _ _ single
    have mc := map_bound (fun s : Seed Vertex => (s.word,8)) ss 8 (fun _ _ => by rfl)
    have short : k+3 ≤ allowance k := by unfold allowance; ring_nf; omega
    constructor
    · apply RowFits.weaken (j:=productionWork k) (i:=allowance k) _ (eb.trans final)
      refine ⟨by simpa [produceRun] using positive.trans (enlarge k),?_⟩
      intro b hb; simp only [produceRun,List.mem_singleton] at hb; subst b
      refine ⟨positive.trans (enlarge k),?_,?_,?_⟩
      · rw [map_result,List.length_map]; exact sn.trans (enlarge k)
      · intro d hd; simp only [List.mem_singleton] at hd; subst d; exact payload.trans short
      · rw [map_result]; intro p hp; obtain ⟨s,hs,rfl⟩ := List.mem_map.mp hp
        exact (seedword positive (sb _ hs)).trans (enlarge k)
    · change 16+_+_ ≤ _
      apply (Nat.le_trans _ (eb.trans final))
      calc
        _ ≤ 16+normalBudget (k+3)+(k*(8+8)+8) := by gcongr; exact mc.trans (by gcongr)
        _ ≤ allowance k := by unfold normalBudget allowance; ring_nf; omega
  | intro a u ss =>
    change 2+Cost.formula a+Cost.use u+Cost.list Cost.seed ss ≤ k at rk
    obtain ⟨sn,sb⟩ := seed_count k (by omega : Cost.list Cost.seed ss ≤ k)
    have uk : Cost.use u ≤ k := by omega
    have port : Cost.vertex u.port ≤ k := by unfold Cost.use at uk; omega
    let rr := rowLookupRun u.port f.rows
    have lk := lookup_bounds f u.port k port fk
    let step := introduceBlockRun a u ss
    have one (b) (m : b∈rr.1) := intro_bounds a u ss b k (by omega) uk (lk.1.entry _ m) sn sb
    let x := mapRun step rr.1
    change RowFits x.1 _ ∧ 8+rr.2+x.2 ≤ _
    constructor
    · dsimp [x]; rw [map_result]
      refine ⟨by simpa using lk.1.count.trans (kb.trans final),?_⟩
      intro b mb; obtain ⟨q,hq,rfl⟩ := List.mem_map.mp mb
      exact (one q hq).1.weaken (eb.trans final)
    · have mc := map_bound step rr.1 big (fun b hb => (one b hb).2)
      have count : rr.1.length ≤ big := lk.1.count.trans kb
      have rc : rr.2 ≤ 8+k*(16+64*k) := lk.2
      calc
        _ ≤ 8+(8+big*(16+64*big))+(big*(big+8)+8) := by
          dsimp [x]; gcongr
          · exact rc.trans (by gcongr)
          · exact mc.trans (by gcongr)
        _ ≤ allowance big := by unfold allowance; ring_nf; omega
  | elim u v ss =>
    change 2+Cost.use u+Cost.use v+Cost.list Cost.seed ss ≤ k at rk
    obtain ⟨sn,sb⟩ := seed_count k (by omega : Cost.list Cost.seed ss ≤ k)
    have uk : Cost.use u ≤ k := by omega
    have uk' : Cost.use v ≤ k := by omega
    have pu : Cost.vertex u.port ≤ k := by unfold Cost.use at uk; omega
    have pv : Cost.vertex v.port ≤ k := by unfold Cost.use at uk'; omega
    let l := rowLookupRun u.port f.rows
    let r := rowLookupRun v.port f.rows
    have lk := lookup_bounds f u.port k pu fk
    have rk := lookup_bounds f v.port k pv fk
    let each := eliminateBlocksRun u v ss
    let step := fun b => mapRun (each b) r.1
    let x := flatMapRun step l.1
    have one (b) (hb : b∈l.1) (e) (he : e∈r.1) := elim_bounds u v ss b e k uk uk' (lk.1.entry _ hb) (rk.1.entry _ he) sn sb
    have sl (b : Block) : (step b).1.length ≤ k := by dsimp [step]; rw [map_result,List.length_map]; exact rk.1.count
    change RowFits x.1 _ ∧ 16+l.2+r.2+x.2 ≤ _
    constructor
    · dsimp [x]; rw [flatMap_result]
      refine ⟨(ProductionRows.Export.flat_length_bound _ _ k (fun b hb => sl b)).trans ?_,?_⟩
      · have hx := Nat.mul_le_mul_right k lk.1.count
        exact hx.trans ((coefficients k).2.2.1.trans (eb.trans final))
      · intro b hb; obtain ⟨a,ha,hb⟩ := List.mem_flatMap.mp hb
        dsimp [step] at hb; rw [map_result] at hb
        obtain ⟨e,he,rfl⟩ := List.mem_map.mp hb
        exact (one _ ha _ he).1.weaken (eb.trans final)
    · have c (b) (hb : b∈l.1) : (step b).2 ≤ big*(big+8)+8 := by
        apply (map_bound _ _ big (fun e he => (one _ hb _ he).2)).trans
        gcongr; exact rk.1.count.trans kb
      have fc := flatMap_bound step l.1 _ big c (fun b hb => (sl b).trans kb)
      have lc : l.2 ≤ 8+k*(16+64*k) := lk.2
      have rc : r.2 ≤ 8+k*(16+64*k) := rk.2
      have ln : l.1.length ≤ big := lk.1.count.trans kb
      calc
        _ ≤ 16+(8+big*(16+64*big))+(8+big*(16+64*big))+(big*((big*(big+8)+8)+8*big+8)+8) := by
          dsimp [x]; gcongr
          · exact lc.trans (by gcongr)
          · exact rc.trans (by gcongr)
          · exact fc.trans (by gcongr)
        _ ≤ allowance big := by unfold allowance; ring_nf; omega

private theorem table_work (f : Stored) (v : Vertex) (g : Graph)
    (k : Nat) (positive : 1 ≤ k) (fk : encodedLength f ≤ k) (vk : Cost.vertex v ≤ k)
    (tk : Cost.productionList (productions g) ≤ k) :
    RowFits (producedRowRun (productions g) f v).1 (allowance (productionWork k)) ∧
      (producedRowRun (productions g) f v).2 ≤ allowance (productionWork k) := by
  let xs := productions g
  let big := productionWork k
  have le : k ≤ big := (enlarge k).trans ((enlarge _).trans (enlarge _))
  have fGraph : Cost.graph f.graph ≤ k := by rw [stored_length] at fk; omega
  have count : xs.length ≤ k := (count_bits (w:=Cost.entry) (by
    intro e; have := vertex_positive e.1; unfold Cost.entry; omega) xs).trans tk
  let process := fun (e : Vertex × ProductionRows.Production) =>
    let eq := vertexRun e.1 v
    if eq.1 then
      let ok := authorizationRun f.graph v e.2
      if ok.1 then let z := produceRun f v e.2; (z.1,16+eq.2+ok.2+z.2)
      else ([],16+eq.2+ok.2)
    else ([],8+eq.2)
  have each (e) (mem : e∈xs) : RowFits (process e).1 big ∧ (process e).2 ≤ 16+3*big := by
    have h := (member_cost Cost.entry xs e mem).trans tk
    have xk : Cost.vertex e.1 ≤ k := by unfold Cost.entry at h; omega
    have pk : Cost.rule e.2 ≤ k := by unfold Cost.entry at h; omega
    have ec : (vertexRun e.1 v).2 ≤ big := by
      apply (vertex_bound _ _).trans
      apply (show 32*(Cost.vertex e.1+Cost.vertex v) ≤ 64*k by omega).trans
      exact (show 64*k ≤ allowance k by unfold allowance; ring_nf; omega).trans ((enlarge _).trans (enlarge _))
    have ac : (authorizationRun f.graph v e.2).2 ≤ big := by
      apply (authorization_bound _ _ _ k fGraph vk pk).trans
      exact (show authorizationBudget k ≤ allowance k by
        unfold authorizationBudget useBudget seedBudget allowance; ring_nf; omega).trans ((enlarge _).trans (enlarge _))
    have pr := production_work f v e.2 k positive fk vk pk
    have nilRow : RowFits [] big := ⟨by simp,by simp⟩
    dsimp only [process]; split <;> try split
    · exact ⟨pr.1,by dsimp; have pc : (produceRun f v e.2).2 ≤ big := pr.2; omega⟩
    · exact ⟨nilRow,by dsimp; omega⟩
    · exact ⟨nilRow,by dsimp; omega⟩
  change RowFits (flatMapRun process xs).1 _ ∧ (flatMapRun process xs).2 ≤ _
  constructor
  · rw [flatMap_result]
    refine ⟨(ProductionRows.Export.flat_length_bound _ _ big (fun e h => (each _ h).1.count)).trans ?_,?_⟩
    · exact (Nat.mul_le_mul_right big (count.trans le)).trans (coefficients big).2.2.1
    · intro b hb; obtain ⟨e,he,hb⟩ := List.mem_flatMap.mp hb
      exact ((each _ he).1.entry _ hb).weaken (enlarge big)
  · apply (flatMap_bound process xs (16+3*big) big (fun e h => (each _ h).2) (fun e h => (each _ h).1.count)).trans
    calc
      _ ≤ big*((16+3*big)+8*big+8)+8 := by gcongr; exact count.trans le
      _ ≤ _ := by change _ ≤ allowance big; unfold allowance; ring_nf; omega

private theorem key_work (f : Stored) (g : Graph) (k : Nat)
    (fk : encodedLength f ≤ k) (gk : Cost.graph g ≤ k) :
    (checkRun (productions g) g f .rowKeyOrder).2 ≤ allowance k := by
  rw [stored_length] at fk
  let keys := mapRun (fun (e : Vertex × Row) => (e.1,8)) f.rows
  have n : f.rows.length ≤ k := (count_bits (w:=keyedRowBits) (by
    intro e; have := vertex_positive e.1; unfold keyedRowBits; omega) _).trans (by omega)
  have member (e) (h : e∈f.rows) : Cost.vertex e.1 ≤ k := by
    have := member_cost keyedRowBits f.rows e h; change Cost.vertex e.1 + Cost.list blockBits e.2 ≤ Cost.list keyedRowBits f.rows at this; omega
  have km : mass Cost.vertex keys.1 ≤ k*k := by
    dsimp [keys,mass]; rw [map_result,List.map_map]
    exact (DLDS.Search.Circuit.sum_map_bound f.rows _ k member).trans (Nat.mul_le_mul_right k n)
  have gm : mass Cost.vertex g.NODES ≤ k := by unfold Cost.graph Cost.list at gk; unfold mass; omega
  have keyCost := map_bound (fun (e : Vertex × Row) => (e.1,8)) f.rows 8 (fun _ _ => by rfl)
  have cmp := listEq_bound vertexRun Cost.vertex 32 vertex_positive vertex_bound keys.1 g.NODES
  change 8+keys.2+(listEqRun vertexRun keys.1 g.NODES).2 ≤ _
  calc
    _ ≤ 8+(k*(8+8)+8)+(32+8)*(1+k*k+k) := by
      dsimp [keys] at *; gcongr
      · exact keyCost.trans (by gcongr)
      · exact cmp.trans (by gcongr)
    _ ≤ _ := by unfold allowance; ring_nf; omega

private theorem position_node (g : Graph) (pos) (mem : pos∈Positions.positions g) :
    match pos with
    | .productionRow _ v | .rootDischarge _ v => v∈g.NODES
    | _ => True := by
  have first {e : Vertex × Nat} (h : e∈g.NODES.zipIdx) : e.1∈g.NODES := by
    rw [← List.zipIdx_map_fst 0 g.NODES]; exact List.mem_map.mpr ⟨e,h,rfl⟩
  simp only [Positions.positions,List.mem_append,List.mem_map,List.mem_filter] at mem
  rcases mem with (m|⟨e,h,rfl⟩)|⟨e,⟨h,_⟩,rfl⟩
  · simp only [List.mem_cons,List.mem_nil_iff,or_false] at m
    rcases m with rfl|rfl|rfl <;> trivial
  · exact first h
  · exact first h

private def workBound (k : Nat) := allowance (allowance (allowance (productionWork k)))

private theorem check_work (g : Graph) (f : Stored) 
    (k : Nat) (positive : 1 ≤ k) (fk : encodedLength f ≤ k) (gk : Cost.graph g ≤ k)
    (tk : Cost.productionList (productions g) ≤ k) (pos) (mem : pos∈Positions.positions g) :
    (checkRun (productions g) g f pos).2 ≤ domainBudget (Cost.graph g)+workBound k := by
  let big := allowance (productionWork k)
  have toProd : k ≤ productionWork k := (enlarge k).trans ((enlarge _).trans (enlarge _))
  have kb : k ≤ big := toProd.trans (enlarge _)
  have fromAllowance : allowance k ≤ big := (enlarge _).trans ((enlarge _).trans (enlarge _))
  have last : allowance big ≤ workBound k := enlarge _
  have out : big ≤ workBound k := (enlarge _).trans last
  have listed := position_node g pos mem
  cases pos with
  | graphIdentity =>
    have G : Cost.graph f.graph ≤ k := by rw [stored_length] at fk; omega
    have h := graph_bound f.graph g
    change (graphRun f.graph g).2 ≤ _
    have one : 160*k ≤ allowance k := by unfold allowance; ring_nf; omega
    have := fromAllowance.trans out; omega
  | rowKeyOrder =>
    have h := key_work f g k fk gk
    exact (h.trans (fromAllowance.trans out)).trans (Nat.le_add_left ..)
  | structuralDomain => exact (domain_bound g).trans (Nat.le_add_right ..)
  | productionRow slot v =>
    have vk := (graph_node_size g v listed).trans gk
    let r := rowLookupRun v f.rows
    let s := producedRowRun (productions g) f v
    have prior := lookup_bounds f v k vk fk
    have produced := table_work f v g k positive fk vk tk
    have rc : r.2 ≤ big := prior.2.trans ((show 8+k*(16+64*k) ≤ allowance k by unfold allowance; ring_nf; omega).trans fromAllowance)
    have sc : s.2 ≤ big := produced.2
    have left := inclusion_work r.1 s.1 big (prior.1.weaken kb) produced.1
    have right := inclusion_work s.1 r.1 big produced.1 (prior.1.weaken kb)
    have bound (x : Nat) : 16+4*x ≤ allowance x := by unfold allowance; ring_nf; omega
    have both : 16+2*big+2*allowance big ≤ workBound k :=
      (show 16+2*big+2*allowance big ≤ 16+4*allowance big by have := enlarge big; omega).trans (bound _)
    change (if (inclusionRun r.1 s.1).1 then
      ((inclusionRun s.1 r.1).1,16+r.2+s.2+(inclusionRun r.1 s.1).2+(inclusionRun s.1 r.1).2)
      else (false,16+r.2+s.2+(inclusionRun r.1 s.1).2)).2 ≤ _
    split <;> dsimp only <;> omega
  | rootDischarge slot v =>
    have vk := (graph_node_size g v listed).trans gk
    let r := rowLookupRun v f.rows
    have prior := lookup_bounds f v k vk fk
    have rc : r.2 ≤ big := prior.2.trans ((show 8+k*(16+64*k) ≤ allowance k by unfold allowance; ring_nf; omega).trans fromAllowance)
    have c := closure_work r.1 k prior.1
    have bound (x : Nat) : 8+2*x ≤ allowance x := by unfold allowance; ring_nf; omega
    change 8+r.2+(rootClosedRun r.1).2 ≤ _
    have total : 8+2*big ≤ workBound k := (bound _).trans last
    omega

/-- An explicit step budget for checking at a listed position using the graph's reconstructed productions. -/
def reconstructedBudget (graphBits storedBits : Nat) :=
  domainBudget graphBits + workBound (1+graphBits+storedBits+DLDS.Size.productionBitBound graphBits)

theorem reconstructed_check_work (d : Graph) (f : Stored) (pos) (hp : pos∈Positions.positions d) :
    (checkRun (productions d) d f pos).2 ≤ reconstructedBudget (Cost.graph d) (encodedLength f) := by
  let n := Cost.graph d
  let k := 1+n+encodedLength f+DLDS.Size.productionBitBound n
  have table := DLDS.Size.productions_bits_le d n (Nat.le_refl _)
  exact check_work d f k (by dsimp [k]; omega) (by dsimp [k]; omega)
    (by dsimp [k,n]; omega) (by dsimp [k]; omega) _ hp

end DLDS.Flow.FactoredCertificate
