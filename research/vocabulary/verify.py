"""Check integrity, provenance and tables without invoking any FoldRAM encoder."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def check(condition, name):
    if not condition:
        raise ValueError(name)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    seen = set()
    for line in (ROOT/"SHA256SUMS.txt").read_text("utf8").splitlines():
        sig, name = line.split("  ", 1)
        p = ROOT/name
        check(p.resolve().is_relative_to(ROOT) and name not in seen, name)
        check(digest(p) == sig, name)
        seen.add(name)
    print("SHA-256 OK", len(seen))
    sys.path.insert(0, str(ROOT))
    import summarize
    from prepare_comparison import OMITTED, prepare
    with TemporaryDirectory() as temp:
        staged = prepare(Path(temp) / "experiment")
        materialized = {p.relative_to(staged).as_posix(): digest(p)
                        for p in staged.rglob("*.py")}
    expected_omissions = {folder + "/" + module
                          for folder in ("FoldRAM", "baseline", "previous")
                          for module in OMITTED}
    def verify_sources(sources, prefix=""):
        for path, value in sources.items():
            name = prefix + path
            if name not in expected_omissions:
                check(materialized.get(name) == value, name)
    print("Unrelated files outside this FRX distribution:", ", ".join(OMITTED))
    proof = ROOT/"proof"
    reader = digest(ROOT/"previous"/"foldfast.py")
    for p in (proof/"runs").glob("*.json"):
        r = json.loads(p.read_text("utf8"))
        verify_sources(r["sources"])
        for run in r["runs"]:
            if run["index"] <= 0:
                check(run["verify"]["reader"] == reader, "reader")
    with TemporaryDirectory() as d:
        summary = summarize.summarize(proof/"runs", Path(d))
        for name in ("Results.csv","Cases.csv","Summary.json"):
            check(digest(Path(d)/name) == digest(proof/name), name)
    print("One-step results OK", summary["reader"])
    s = json.loads((proof/"stream.json").read_text("utf8"))
    check(digest(ROOT/"multigroup.py") == s["script_sha"], "stream script")
    verify_sources(s["sources"], "FoldRAM/")
    ref = s["policies"]["learn_matched"]["rows"]
    for policy, run in s["policies"].items():
        check(run["verify"] == dict(reader_sha=reader, full_files=10, pages=10240, boundaries=10230), "coverage")
        check(list(run["rows"]) == list(s["inputs"]), "trajectory")
        for name, r in run["rows"].items():
            check(r["input_sha"] == s["inputs"][name]["sha"], name)
            check(r["frx_B"] == sum(r[k+"_B"] for k in ("header","index","dictionary","records","padding")), name)
            check(r["state_B"] == sum(r["state_files_B"].values()), name)
            check(r["frx_B"] <= r["abcd_B"], name)
            check(r["frx_B"]-ref[name]["frx_B"] == r["delta_B"], name)
            check((r["frx_sha"] == ref[name]["frx_sha"]) == r["identical"], name)
            if policy == "vocab-exact":
                check(r["identical"], "exact drift")
        for key, skip in (("all",0),("after_warmup",1)):
            rows = list(run["rows"].values())[skip:]
            totals = {"files":len(rows), "peak_state_B":max(r["state_B"] for r in rows),
                      "final_state_B":rows[-1]["state_B"]}
            for field in ("frx_B","delta_B","train_calls","identical"):
                totals[field] = sum(r[field] for r in rows)
            check(totals == run["totals"][key], policy)
    print("Stream results OK", len(s["policies"]), "policies")
    import statistics
    c = json.loads((proof/"crossover.json").read_text("utf8"))
    verify_sources(c["sources"])
    check(len(c["runs"])==3, "three more seeds")
    for run in c["runs"]:
        check(len(run["rows"])==96, "crossover size")
        check({v["reader"] for v in run["verify"].values()}=={reader}, "reader")
        check(all(v["files"]==6 for v in run["verify"].values()), "reader coverage")
        for k in ("model.json","model.json.dicts"):
            check(run["initial"]["candidate"][k]==run["initial"]["vocab"][k], "state")
    cases = ("replace_0","replace_4","snapshot_2","snapshot_32","appended_refs","short_tail")
    for name, subset in {"all":cases, "redraw":cases[:2],"snapshot":cases[2:4],"same_training":cases[4:]}.items():
        for mode in ("learn","candidate","vocab","vocab-exact"):
            points=[]
            for run in c["runs"]:
                for case in subset:
                    obs = [r for r in run["rows"] if r["key"]==case and r["mode"]==mode]
                    check(len(obs)==4 and len({r["sha"] for r in obs})==1, "repeatability")
                    control = next(r for r in run["rows"] if r["mode"]=="learn" and r["key"]==case)
                    check(all(r["input_sha"]==control["input_sha"] for r in obs), "matched data")
                    if mode=="vocab-exact":
                        check(obs[0]["sha"]==control["sha"], "exact result")
                    points.append([statistics.median(r[k] for r in obs) for k in ("wall_ns","cpu_ns","frx_B","calls")])
            wall, cpu, size, calls = map(sum,zip(*points))
            item = c["summary"][name][mode]
            check((wall/1e6,cpu/1e6,size,calls)==tuple(item[k] for k in ("wall_ms","cpu_ms","FRX_B","calls")), name)
            check(item["vs_learn"]==c["summary"][name]["learn"]["wall_ms"]/item["wall_ms"], "speed")
    print("Crossover OK", len(c["runs"]), "seeds")


if __name__ == "__main__":
    main()
