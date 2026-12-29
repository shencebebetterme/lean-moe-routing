import Cli

open Lean Moe.EP

deriving instance FromJson for Moe.EP.Trace
deriving instance FromJson for Moe.EP.Event

namespace Moe.Cli.Parallel

private def parse (raw : String) : Except String (Json × Nat) := do
  if raw.utf8ByteSize > 65536 then throw "EP file exceeds 64 KiB"
  let mut depth := 0
  let mut fields := 0
  let mut digits := 0
  let mut quoted := false
  for c in raw do
    if c == '\\' then throw "escaped strings unsupported"
    if c == '"' then quoted := !quoted
    else if !quoted then
      if c == '{' || c == '[' then depth := depth + 1
      if depth > 7 then throw "excessive nesting"
      if c == '}' || c == ']' then depth := depth - 1
      if c == ':' then fields := fields + 1
      if c == '.' || c == 'e' || c == 'E' then throw "plain decimal integers required"
      if c.isDigit then digits := digits + 1 else digits := 0
      if digits > 20 then throw "integer exceeds 20 digits"
  return (← Json.parse raw, fields)

private def event (j : Json) : Except String Event := do
  unless (← j.getObj?).size == 6 && (← j.getObjValAs? String "op") == "all_to_all" &&
      (← j.getObjValAs? String "dtype") == "int64" do
    throw "expected int64 all_to_all"
  let e : Event ← fromJson? j
  unless (e.input ++ e.output).all (fun i => -2^63 ≤ i && i < 2^63) do
    throw "out of int64 range"
  return e

def decodeEP (a b : String) : Except String (EP.Trace × List Rank) := do
  let (model, fields) ← parse a
  unless fields == 13 && (← model.getObj?).size == 13 do throw "expected 13 unique EP keys"
  let t : EP.Trace ← fromJson? model
  unless t.world ≤ 16 && t.n ≤ 64 && t.scores.length ≤ 128 &&
      t.width * t.n ≤ 2048 && t.k * t.scores.length ≤ 512 do
    throw "EP trace exceeds limits"
  let (transport, count) ← parse b
  let ranks ← transport.getObjValAs? (List Json) "ranks"
  unless count == 3 + ranks.length * 14 && (← transport.getObj?).size == 3 &&
      (← transport.getObjValAs? Nat "version") == 1 &&
      (← transport.getObjValAs? (List Nat) "group") == List.range ranks.length do
    throw "expected version 1 and ordered contiguous process group"
  let rs ← ranks.mapM fun r => do
    unless (← r.getObj?).size == 2 do throw "expected rank and events"
    let [f, g] ← r.getObjValAs? (List Json) "events" | throw "expected two events per rank"
    pure (Rank.mk (← r.getObjValAs? Nat "rank") (← event f) (← event g))
  return (t, rs)

private def failure (t : EP.Trace) (rs : List Rank) : String := Id.run do
  if !t.shape then return "shape"
  if !check t.n t.width t.selected t.grid then return "slots"
  if t.observed.flatten != readings t.responses t.grid then return "observed"
  if rs != t.transport then return "transport"
  if t.undo rs != t.ordered then return "inverse"
  if !t.consistent then return "weights"
  return "combined"

private def literal [Repr α] (x : α) := (reprStr x).replace "\n" " "

def replay (t : EP.Trace) (rs : List Rank) : String := Id.run do
  let mut lines := [
    "import Moe",
    "open Moe Moe.EP",
    "namespace Captured",
    "set_option maxRecDepth 8192",
    "set_option maxHeartbeats 4000000",
    s!"def trace : Moe.EP.Trace := {literal t}",
    s!"def ranks : List Moe.EP.Rank := {literal rs}",
    s!"theorem verdict : trace.accept ranks = {t.accept rs} := by decide +kernel",
    "#print axioms verdict"]
  if t.accept rs then
    lines := lines ++ [
      "theorem outputs : trace.combined = reference (weighted trace.gates trace.responses) trace.selected :=",
      "  Moe.EP.Trace.combined_exact verdict",
      "#print axioms outputs"]
  return String.intercalate "\n" (lines ++ ["end Captured", ""])

def runEP (emit : Bool) (a b : String) : IO UInt32 := do
  let raw ← IO.FS.readFile a
  let wire ← IO.FS.readFile b
  match decodeEP raw wire with
  | .error e => IO.eprintln e; return 2
  | .ok (t, rs) =>
    if emit then
      unless raw.utf8ByteSize + wire.utf8ByteSize ≤ 16384 && t.n * t.scores.length ≤ 64 &&
          t.width * t.n ≤ 128 && t.world ≤ 4 do
        IO.eprintln "EP replay limit exceeded"
        return 2
      IO.print (replay t rs)
      return 0
    if t.accept rs then
      IO.println (Json.mkObj [("valid", true), ("combined", toJson t.combined),
        ("jobs", toJson t.work.length), ("world", toJson t.world)]).compress
      return 0
    IO.println (Json.mkObj [("valid", false), ("error", toJson (failure t rs))]).compress
    return 1

end Moe.Cli.Parallel
