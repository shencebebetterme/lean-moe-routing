import Moe
import Lean.Data.Json

/-!
# Data boundary

A deliberately narrow JSON dialect keeps the evidence easy to inspect.
The parser and rendering are outside the mathematical model. A generated
Lean file reifies its inputs as literals and rechecks the logical verdict.
-/

open Lean
namespace Moe.Cli

structure Request where
  n : Nat
  k : Nat
  cap : Nat
  ε : Nat
  scores : Matrix
  provided : Option Grid
  values : Option Data

def Request.ys (r : Request) := route r.n r.k r.scores
def Request.grid (r : Request) := r.provided.getD (pack r.n r.cap (jobs r.ys))
def Request.ok (r : Request) := accept r.n r.k r.cap r.scores r.grid r.values

private def parse (raw : String) : Except String Json := do
  if raw.utf8ByteSize > 2097152 then throw "input exceeds 2 MiB"
  let mut quoted := false
  let mut depth := 0
  let mut digits := 0
  let mut colons := 0
  for c in raw do
    if c == '\\' then throw "escapes are not part of this format"
    if c == '"' then
      quoted := !quoted
    else if !quoted then
      if c == '{' || c == '[' then
        depth := depth + 1
        if depth > 5 then throw "too many levels of nesting"
      if c == '}' || c == ']' then depth := depth - 1
      if c == ':' then colons := colons + 1
      if c == '.' || c == 'e' || c == 'E' then throw "use plain decimal integers"
      if c.isDigit then
        digits := digits + 1
        if digits > 96 then throw "integers must fit 96 decimal digits"
      else digits := 0
  let j ← Json.parse raw
  let obj ← j.getObj?
  if obj.size != colons then throw "duplicate fields or nested objects"
  let allowed := ["mode", "scores", "k", "capacity", "epsilon", "gates", "responses",
    "packed", "observed", "combined"]
  for (key, _) in obj.toList do
    if !allowed.contains key then throw s!"unknown field '{key}'"
  return j

private def read [FromJson α] (j : Json) (field : String) : Except String α := do
  let v ← j.getObjVal? field
  match fromJson? v with
  | .ok x => return x
  | .error err => throw (field ++ " " ++ err)

private def optional [FromJson α] (j : Json) (field : String) : Except String (Option α) := do
  if (j.getObjVal? field).isOk then return some (← read j field)
  return none

def fitsTable {α : Type} (rows cells : Nat) (xs : List (List α)) : Bool :=
  xs.length ≤ rows && xs.foldl (fun n xs => n + xs.length) 0 ≤ cells

def decode (raw : String) : Except String Request := do
  let j ← parse raw
  let scores : Matrix ← read j "scores"
  let k : Nat ← read j "k"
  let cap : Nat ← read j "capacity"
  let ε := (← optional j "epsilon").getD (0 : Nat)
  let tokens := scores.length
  let n := (scores.head?.getD []).length
  if tokens == 0 || tokens > 256 || n == 0 || n > 128 then
    throw "scores requires 1..256 tokens and 1..128 experts"
  if !scores.all (fun row => row.length == n) then throw "scores must be rectangular"
  if k == 0 || k > n then throw "k must be in 1..experts"
  if cap * n > 16384 || k * tokens > 4096 then throw "limit of 16384 slots and 4096 jobs"
  let provided : Option Grid ← optional j "packed"
  let mode : String := (← optional j "mode").getD (if provided.isSome then "check" else "plan")
  if mode != "plan" && mode != "check" then throw "unknown mode"
  if mode == "plan" && provided.isSome then throw "plan cannot take packed"
  if mode == "check" && provided.isNone then throw "check requires packed"
  if let some g := provided then
    unless fitsTable 256 16384 g do throw "packed exceeds size limit"
  let gates : Option Matrix ← optional j "gates"
  let res : Option Matrix ← optional j "responses"
  let obs : Option Observed ← optional j "observed"
  let claimed : Option (List Int) ← optional j "combined"
  unless fitsTable 256 16384 (obs.getD []) do throw "observed exceeds size limit"
  if (claimed.getD []).length > 256 then throw "combined exceeds size limit"
  if mode == "plan" && (obs.isSome || claimed.isSome) then
    throw "use check for recorded observations"
  let values ← match gates, res with
    | none, none => do
      if obs.isSome || claimed.isSome then throw "observations require gates and responses"
      pure none
    | some gate, some response => do
      for m in [gate, response] do
        if m.length != tokens || !m.all (fun row => row.length == n) then
          throw "gates and responses must have the same shape as scores"
      pure (some (Data.mk gate response obs claimed))
    | _, _ => throw "gates and responses must be supplied together"
  return ⟨n, k, cap, ε, scores, provided, values⟩

private def margin (r : Request) (token : Nat) (row : List Int) : Json := Id.run do
  let s := lookup row
  let ok := stable r.n r.k r.ε s
  let mut facts : List (String × Json) := [("token", token), ("stable", ok)]
  if let some c := boundary r.n r.k s then
    facts := facts ++ [("lastIn", toJson c.selected), ("firstOut", c.excluded),
      ("gap", toJson (s c.selected - s c.excluded)), ("firstBreak", c.firstBreak s)]
  if !ok then
    let t := adverse r.n r.k r.ε s
    facts := facts ++ [("witness", Json.mkObj [
      ("scores", toJson ((List.range r.n).map t)), ("selected", toJson (top r.n r.k t))])]
  return Json.mkObj facts

private def stressCase (r : Request) (w : List Nat) (peak : Nat) : Json :=
  let e := w.idxOf peak
  let scores := stress r.n r.ε e r.scores
  Json.mkObj [("expert", e), ("load", peak), ("scores", toJson scores),
    ("selected", toJson (route r.n r.k scores))]

private def problem (reason : String) (details : List (String × Json) := []) : Json :=
  Json.mkObj (("reason", toJson reason) :: details)

/-- Explanations are outside the logical checker. They never grant permission. -/
private def diagnose (r : Request) (g : Grid) (ys : Selection) (load : List Nat) :
    Json := Id.run do
  if let some e := load.findIdx? (· > r.cap) then
    return problem "capacity" [("expert", e), ("load", toJson load[e]?)]
  if !rectangular r.n r.cap g then
    return problem "shape" [("rowLengths", toJson (g.map List.length))]
  let mut seen : Std.HashSet Origin := {}
  for row in g, e in [:g.length] do
    for cell in row, i in [:row.length] do
      if let some o := cell then
        let expected := ys[o.1]?.bind (·[o.2]?)
        let details : List (String × Json) :=
          [("expert", e), ("offset", i), ("origin", toJson o)]
        if expected.isNone then return problem "invalidOrigin" details
        if expected != some e then
          return problem "wrongExpert" (("expected", toJson expected) :: details)
        if seen.contains o then return problem "duplicateOrigin" details
        seen := seen.insert o
  for j in jobs ys do
    if !seen.contains j.2 then
      return problem "missingOrigin" [("expert", j.1), ("origin", toJson j.2)]
  if let some d := r.values then
    if let some obs := d.observed then
      let expected := readings d.responses g
      if obs != expected then return problem "workerReadings" [("expected", toJson expected)]
    if let some recorded := d.claimed then
      let expected := reference d.cost ys
      if recorded != expected then return problem "combined" [("expected", toJson expected)]
  return problem "rejected"

def report (r : Request) : Json := Id.run do
  let ys := r.ys
  let work := jobs ys
  let load := loads r.n work
  let need := load.foldl max 0
  let w := worstLoads r.n r.k r.ε r.scores
  let peak := w.foldl max 0
  let canonical := pack r.n r.cap work
  let g := r.provided.getD canonical
  let ok := accept r.n r.k r.cap r.scores g r.values
  let mut out : List (String × Json) := [
    ("mode", toJson (if r.provided.isSome then "check" else "plan")),
    ("valid", ok), ("tokens", ys.length), ("experts", r.n), ("k", r.k),
    ("epsilon", r.ε), ("capacity", r.cap), ("loads", toJson load),
    ("requiredCapacity", need), ("worstLoads", toJson w), ("robustCapacity", peak),
    ("robustFits", decide (peak ≤ r.cap)), ("selected", toJson ys),
    ("setStable", (flags r.n r.k r.ε r.scores).all id),
    ("margins", toJson (r.scores.mapIdx (margin r))),
    ("packed", if ok then toJson g else Json.null)]
  if peak > r.cap then out := ("stress", stressCase r w peak) :: out
  if !ok then
    out := ("error", diagnose r g ys load) :: out
  else
    out := ("canonical", decide (g = canonical)) :: out
    if let some d := r.values then
      out := ("combined", toJson (combine d.cost g ys.length)) ::
        ("observed", toJson (readings d.responses g)) :: out
  return Json.mkObj out

end Moe.Cli
