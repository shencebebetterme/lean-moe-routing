import Moe

open Moe

namespace Examples

/-- The same two-tick gap gives different guarantees because ties favor ID 0. -/
def pair : Matrix := [[2, 0], [0, 2]]

example : route 2 1 pair = [[0], [1]] := by decide +kernel
example : flags 2 1 1 pair = [true, false] := by decide +kernel
example : loads 2 (jobs (route 2 1 pair)) = [1, 1] := by decide +kernel
example : worstLoads 2 1 1 pair = [2, 1] := by decide +kernel
example : stress 2 1 0 pair = [[3,-1], [1,1]] := by decide +kernel
example : route 2 1 (stress 2 1 0 pair) = [[0],[0]] := by decide +kernel

theorem uniform_minimum (cap : Nat) :
    (∀ ys, Nearby 2 1 pair ys → ∃ g, check 2 cap (route 2 1 ys) g = true) ↔
      2 ≤ cap := by
  rw [← robust_capacity_iff _ (by decide)]
  have v : robustCapacity 2 1 1 pair = 2 := by decide +kernel
  rw [v]

/-- All three tokens below request two experts. Physical rows may be
arbitrarily permuted as long as live jobs and padding still fit. -/
def batch : Matrix := [[9, 7, 7], [4, 8, 6], [5, 5, 5]]
def routing := route 3 2 batch

def rearranged : Grid :=
  [[some (2,0), none, some (0,0)],
   [some (1,0), some (0,1), some (2,1)],
   [none, some (1,1), none]]

theorem accepted : check 3 3 routing rearranged = true := by decide +kernel

example (f : Value) : combine f rearranged 3 = reference f routing := by
  have len : routing.length = 3 := by decide +kernel
  rw [← len]
  exact combine_eq accepted _

/-- Source (0,0) is duplicated and (2,0) vanishes. Every expert count is
unchanged, even though two weighted sums differ. -/
def duplicate : Grid :=
  [[some (0,0), none, some (0,0)],
   [some (1,0), some (0,1), some (2,1)],
   [none, some (1,1), none]]

theorem count_blind :
    loads 3 (unpack rearranged) = loads 3 (unpack duplicate) ∧
    check 3 3 routing duplicate = false ∧
    combine (fun t e => t + e + 1) rearranged 3 ≠
      combine (fun t e => t + e + 1) duplicate 3 := by decide +kernel

/-- The slot of both experts changes with the score order, even though
every possible perturbation retains the two-element set. -/
example :
    stable 3 2 1 (lookup [3,3,0]) = true ∧
    Within 3 1 (lookup [3,3,0]) (lookup [2,4,0]) ∧
    top 3 2 (lookup [3,3,0]) ≠ top 3 2 (lookup [2,4,0]) := by
  refine ⟨by decide +kernel, ?_, by decide +kernel⟩
  intro i hi
  have : i = 0 ∨ i = 1 ∨ i = 2 := by omega
  rcases this with rfl | rfl | rfl <;> decide +kernel

end Examples
