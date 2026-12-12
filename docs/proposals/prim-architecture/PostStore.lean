-- SPDX-License-Identifier: MIT
prelude

-- S includes the ordered event history. N includes the exit map.
-- The caller must prove the store simulation and the decoder contract.
theorem PostStore
    (S N : Type) (rel : S → N → Prop)
    (put : S → S) (emit : N → N) (decode : N → S) (k : S → S)
    (step : ∀ s n, rel s n → rel (put s) (emit n))
    (restore : ∀ s n, rel s n → ∀ Q : S → Prop, Q s → Q (decode n))
    (s : S) (n : N) (r : rel s n) (P : S → Prop)
    (h : P (k (put s))) : P (k (decode (emit n))) :=
  restore (put s) (emit n) (step s n r) (fun t => P (k t)) h
