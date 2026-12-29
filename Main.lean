import Cli.Proof
import Cli.Parallel

open Lean Moe.Cli

private def usage : String :=
  "moe [INPUT.json]           plan or check a dispatch (JSON lines on stdin)\n" ++
  "moe --emit-lean INPUT.json   print a small replayable certificate\n" ++
  "moe [--emit-lean] --ep MODEL.json TRANSPORT.json   check or replay expert parallelism\n" ++
  "exit 0 accepted, 1 rejected, 2 malformed input, usage or I/O error"

private def bad (message : String) : Json := Json.mkObj [
  ("valid", false), ("error", Json.mkObj [("reason", "input"), ("detail", message)])]

private def runReport (raw : String) : IO UInt32 := do
  match decode raw with
  | .error e =>
    IO.println (bad e).compress
    return 2
  | .ok req =>
    let result := report req
    IO.println result.compress
    return if result.getObjValD "valid" == Json.bool true then 0 else 1

private def run : List String → IO UInt32
  | ["--help"] => do IO.println usage; return 0
  | ["--ep", model, wire] => Parallel.runEP false model wire
  | ["--emit-lean", "--ep", model, wire] => Parallel.runEP true model wire
  | ["--emit-lean", path] => do
    match decode (← IO.FS.readFile path) with
    | .error e => IO.eprintln e; return 2
    | .ok req =>
      unless req.fitsReplay do
        IO.eprintln "certificate limit exceeded (64 scores or outputs, 128 rows or slots per physical table)"
        return 2
      IO.print (certificate req)
      return 0
  | [] => do
    let input ← IO.getStdin
    let mut status := 0
    repeat
      let line ← input.getLine
      if line.isEmpty then break
      unless line.trimAscii.isEmpty do status := max status (← runReport line)
    return status
  | [path] => do
    if path.startsWith "--" then IO.eprintln usage; return 2
    runReport (← IO.FS.readFile path)
  | _ => do IO.eprintln usage; return 2

def main (args : List String) : IO UInt32 := do
  try
    run args
  catch e =>
    IO.eprintln (toString e)
    return 2
