import Cli

/-!
# Portable kernel replay

Only checked numeric records feed the generated source. Neither JSON keys,
file names, user strings nor diagnostic text become Lean source code.
-/

namespace Moe.Cli
private def literal [Repr α] (x : α) : String := (reprStr x).replace "\n" " "

/-- Bound all supplied literals, including ill-shaped claims on rejected traces. -/
def Request.fitsReplay (r : Request) : Bool :=
  r.n * r.scores.length ≤ 64 && r.n * r.cap ≤ 128 &&
  fitsTable 128 128 (r.provided.getD []) &&
  fitsTable 128 128 ((r.values.bind Data.observed).getD []) &&
  ((r.values.bind Data.claimed).getD []).length ≤ 64

def certificate (r : Request) : String := Id.run do
  let need := required r.n (jobs r.ys)
  let worst := robustCapacity r.n r.k r.ε r.scores
  let mut lines := [
    "import Moe",
    "",
    "open Moe",
    "namespace Captured",
    "set_option maxRecDepth 8192",
    "set_option maxHeartbeats 2000000",
    "",
    s!"def scores : Matrix := {literal r.scores}",
    s!"def n : Nat := {r.n}",
    s!"def k : Nat := {r.k}",
    s!"def width : Nat := {r.cap}",
    s!"def budget : Nat := {r.ε}",
    s!"def grid : Grid := {literal r.grid}",
    s!"def values : Option Data := {literal r.values}",
    "def selected := route n k scores",
    "",
    s!"theorem selection : selected = {literal r.ys} := by decide +kernel",
    s!"theorem loads_current : loads n (jobs selected) = {literal (loads r.n (jobs r.ys))} := by decide +kernel",
    s!"theorem loads_worst : worstLoads n k budget scores = {literal (worstLoads r.n r.k r.ε r.scores)} := by decide +kernel",
    s!"theorem mask : flags n k budget scores = {literal (flags r.n r.k r.ε r.scores)} := by decide +kernel",
    "",
    "theorem capacity_now (c : Nat) :",
    s!"    (∃ g, check n c selected g = true) ↔ {need} ≤ c := by",
    "  unfold selected",
    "  rw [feasible]",
    s!"  have h : required n (jobs (route n k scores)) = {need} := by decide +kernel",
    "  rw [h]",
    "",
    "theorem capacity_universal (c : Nat) :",
    "    (∀ s, Nearby n budget scores s → ∃ g, check n c (route n k s) g = true) ↔",
    s!"      {worst} ≤ c := by",
    "  rw [← robust_capacity_iff _ (by decide)]",
    s!"  have h : robustCapacity n k budget scores = {worst} := by decide +kernel",
    "  rw [h]",
    "",
    s!"theorem verdict : accept n k width scores grid values = {r.ok} := by decide +kernel",
    "#print axioms capacity_universal",
    "#print axioms verdict"]
  if r.ok then
    lines := lines ++ [
      "",
      "theorem exact (f : Value) :",
      "    combine f grid selected.length = reference f selected :=",
      "  combine_eq (accept_grid verdict) f",
      "#print axioms exact"]
    if let some d := r.values then
      lines := lines ++ [
        "theorem outputs :",
        s!"    combine (weighted {literal d.gates} {literal d.responses}) grid selected.length =",
        s!"      {literal (combine d.cost r.grid r.ys.length)} := by decide +kernel",
        "#print axioms outputs"]
  else
    lines := lines ++ [
      "",
      "theorem rejected : accept n k width scores grid values ≠ true := by simp [verdict]"]
  return String.intercalate "\n" (lines ++ ["", "end Captured", ""])

end Moe.Cli
