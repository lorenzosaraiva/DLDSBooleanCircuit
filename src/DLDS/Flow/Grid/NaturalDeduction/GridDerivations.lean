import Mathlib.Data.List.Nodup

 

open scoped Classical

namespace DLDS.Flow.Semantic



private lemma eraseDupsBy_loop_nodup {α : Type*} [BEq α] [LawfulBEq α] :
    ∀ (xs acc : List α), acc.Nodup →
      (List.eraseDupsBy.loop (fun x y : α => x == y) xs acc).Nodup
  | [], acc, hacc => by
      rw [List.eraseDupsBy.loop.eq_1]
      exact List.nodup_reverse.mpr hacc
  | a :: xs, acc, hacc => by
      rw [List.eraseDupsBy.loop.eq_2]
      cases h : acc.any (fun y => a == y)
      · apply eraseDupsBy_loop_nodup xs (a :: acc)
        exact List.nodup_cons.mpr ⟨by
          intro hmem
          have hany : acc.any (fun y => a == y) = true := by
            rw [List.any_eq_true]
            exact ⟨a, hmem, by simp⟩
          rw [h] at hany
          contradiction, hacc⟩
      · exact eraseDupsBy_loop_nodup xs acc hacc

lemma List.eraseDups_nodup' {α : Type*} [BEq α] [LawfulBEq α] (l : List α) :
    l.eraseDups.Nodup := by
  rw [List.eraseDups.eq_1]
  exact eraseDupsBy_loop_nodup l [] (by simp)






end DLDS.Flow.Semantic
