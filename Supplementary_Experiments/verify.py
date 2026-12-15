"""Check the archived results or prepare machine-local split lists."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import math

HERE = Path(__file__).resolve().parent

def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))

def verify():
    results = read("paired_summary.json")
    settings = read("inherited_settings.json")
    print("Model / test subset: single P (%), merged P (%), change (pp)")
    for src in ("rf", "md"):
        for model in ("yolo11n", "sgs_net"):
            key = src + "_" + model
            group = results[key]
            rows = group["per_seed"]
            if [r["seed"] for r in rows] != [0,26,42]:
                raise ValueError(key)
            for r in rows:
                if settings[f"{model}_seed{r['seed']}"]["seed"] != r["seed"]:
                    raise ValueError("seed mismatch")
            for m in ("precision","recall","map50","map50_95"):
                delta = [r["merged"][m]-r["single"][m] for r in rows]
                for r,x in zip(rows,delta):
                    if not math.isclose(x,r["delta"][m],abs_tol=1e-10):
                        raise ValueError((key,m))
                for field,fn in [("mean_delta",mean),("sd_delta",stdev)]:
                    if not math.isclose(fn(delta),group[field][m],abs_tol=1e-10):
                        raise ValueError((key,m,field))
            values = [[100*r[t]["precision"] for r in rows] for t in ("single","merged")]
            print(key,*(f"{mean(v):.2f}+/-{stdev(v):.2f}" for v in values),
                  f"{100*group['mean_delta']['precision']:+.2f}")
    with (HERE/"coverage.csv").open(encoding="utf-8-sig") as f:
        counts={(r["source"],r["split"]):int(r["images"]) for r in csv.DictReader(f)}
    seen=set()
    for split,total in zip(("train","val","test"),(6737,1926,960)):
        for src in ("rf","md"):
            names = (HERE/src/(split+".txt")).read_text(encoding="utf8").splitlines()
            if len(names)!=counts[src,split]:
                raise ValueError((src,split))
            for x in names:
                p=Path(x)
                if p.stem in seen or p.parent.name!=split:
                    raise ValueError(x)
                seen.add(p.stem)
        if sum(counts[s,split] for s in ("rf","md"))!=total:
            raise ValueError(split)
    print(len(seen),"unique file stems across six lists")

def prepare(root, out):
    root=root.resolve()
    out=out.resolve()
    jobs={}
    for src in ("rf","md"):
        cfg=read(src+"/data.yaml")
        cfg["path"]=str(out/src)
        for split in ("train","val","test"):
            names=(HERE/src/(split+".txt")).read_text(encoding="utf8").splitlines()
            images=[root/"images"/split/Path(n).name for n in names]
            for img in images:
                for p in (img, root/"labels"/split/(img.stem+".txt")):
                    if not p.is_file():
                        raise FileNotFoundError(p)
            jobs[out/src/(split+".txt")]="".join(str(i)+"\n" for i in images)
        jobs[out/src/"data.yaml"]=json.dumps(cfg,indent=2)
    out.mkdir(parents=True,exist_ok=False)
    for dest,content in jobs.items():
        dest.parent.mkdir(exist_ok=True)
        dest.write_text(content,encoding="utf8")
    (out/"coverage.csv").write_bytes((HERE/"coverage.csv").read_bytes())

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--out",type=Path,default=Path("local_splits"))
    args=parser.parse_args()
    verify()
    if args.data:
        prepare(args.data,args.out)
