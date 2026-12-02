"""
Automatic distillation loop (night shift): turn accumulated verified traces into
a new adapter and promote it only if it wins without forgetting.

State machine per role, persisted in state/autodistill/<role>.json, advanced by
`tick` (safe to call from a schedule; each call does one step and returns):

  idle        collect new oracle-verified traces; if >= min_new_rows, merge with
              everything consumed so far, upload, launch AutoScientist -> training
  training    poll the run; on success download the adapter -> evaluating
              (in CI with AUTODISTILL_DELEGATE=1: dispatch the parallel adapter-eval
              workflow instead -> awaiting_eval, then apply its decision)
  evaluating  score challenger (and champion where missing) on every suite:
              all families ever trained, test + OOD splits, held-out seeds;
              AdapterRegistry decides (margin on mean test, no extra wrong,
              no per-suite drop beyond tolerance) -> idle

    python src/autodistill.py tick --role answerer --traces state/cycle_live/distill_train.jsonl
    python src/autodistill.py status --role answerer
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "evals"))

from adapters import AdapterRegistry   # noqa: E402
from constitution import require_intact  # noqa: E402

SUFFIX = " Reply with only the final answer."
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def register_known_families():
    """Model-proposed families live outside the code; register them so their
    traces are recognised and their held-out suites can be sampled."""
    from task_families import register_family
    path = os.path.join(ROOT, "docs", "results", "cur2", "families.json")
    if os.path.exists(path):
        for f in json.load(open(path, encoding="utf-8")):
            register_family(f["name"], f["code"])


def _family_of(task: str):
    from task_families import DYNAMIC, FAMILIES, sample
    from curriculum import _template
    t = _template(task.replace(SUFFIX, ""))
    for f in list(FAMILIES) + list(DYNAMIC):
        if _template(sample(f, 1, 0)[0][0]) == t:
            return f
    return None


def families_in(path: str) -> set:
    out = set()
    for line in open(path, encoding="utf-8"):
        f = _family_of(json.loads(line)["instruction"])
        if f:
            out.add(f)
    return out


def _gh(method, path, body=None, raw=False):
    """Minimal GitHub REST call with the workflow's GITHUB_TOKEN (CI only)."""
    import urllib.request
    url = f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}{path}"
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"],
                                          "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req) as r:
        data = r.read()
        return data if raw else (json.loads(data) if data else None)


def _download_artifact(artifact_id) -> dict:
    """Artifact zips redirect to blob storage, which must not receive the token."""
    import io
    import urllib.request
    import zipfile

    class NoAuthRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            new = super().redirect_request(req, fp, code, msg, headers, newurl)
            if new is not None:
                new.remove_header("Authorization")
            return new
    url = f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{artifact_id}/zip"
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"]})
    data = urllib.request.build_opener(NoAuthRedirect).open(req).read()
    z = zipfile.ZipFile(io.BytesIO(data))
    return {n: z.read(n) for n in z.namelist()}


class AutoDistill:
    def __init__(self, role, state_dir, registry_path, base_model="Qwen/Qwen3.5-2B", min_new_rows=300,
                 n_eval=20, iterations=2):
        self.role, self.dir = role, state_dir
        self.path = os.path.join(state_dir, f"{role}.json")
        self.registry = AdapterRegistry.load(registry_path)
        self.registry.tolerance = 0.10      # n_eval=20 per cell: one item = 5 points
        self.base, self.min_new, self.n_eval, self.iterations = base_model, min_new_rows, n_eval, iterations
        self.s = json.load(open(self.path)) if os.path.exists(self.path) else {
            "phase": "idle", "consumed": {}, "families": [], "version": 0, "log": []}

    def save(self):
        os.makedirs(self.dir, exist_ok=True)
        json.dump(self.s, open(self.path, "w"), indent=2)

    def _log(self, msg):
        self.s["log"].append(msg)
        print(msg, flush=True)

    # --- phases -------------------------------------------------------------
    def collect(self, trace_files):
        new = []
        for fpath in trace_files:
            for line in open(fpath, encoding="utf-8"):
                row = json.loads(line)
                key = hashlib.sha256(row["instruction"].encode()).hexdigest()[:20]
                if key not in self.s["consumed"]:
                    new.append((key, row))
        return list({k: r for k, r in new}.values()), {k for k, _ in new}

    def retrain(self):
        """Relaunch training on the current merged dataset (e.g. after a recipe fix),
        without requiring new data. The result still has to win the champion gate."""
        require_intact()
        assert self.s["phase"] == "idle" and self.s.get("dataset"), "retrain only from idle with a dataset"
        import adaption
        c = adaption.Adaption(timeout=300)
        self.s["version"] += 1
        ds = c.datasets.upload_file(self.s["dataset"], name=f"agi-autodistill-{self.role}-v{self.s['version']}",
                                    processing_mode="raw",
                                    column_mapping={"prompt": "instruction", "completion": "response"})
        c.datasets.wait_for_completion(ds.dataset_id)
        run = c.autoscientist.create(dataset_id=ds.dataset_id, model=self.base, training_method="instruction",
                                     max_iterations=self.iterations, idempotency_key=f"autodistill-{ds.dataset_id}")
        self.s.update(phase="training", run_id=run.id)
        self._log(f"retrain: v{self.s['version']} on {self.s['dataset']} ({self.iterations} iterations), run {run.id}")
        return self.save()

    def tick(self, trace_files):
        require_intact()
        ph = self.s["phase"]
        if ph == "idle":
            rows, keys = self.collect(trace_files)
            if len(rows) < self.min_new:
                self._log(f"idle: {len(rows)} new verified rows < {self.min_new}, waiting for more data")
                return self.save()
            fams = set(self.s["families"])
            for r in rows:
                f = _family_of(r["instruction"])
                if f:
                    fams.add(f)
            self.s["version"] += 1
            data = os.path.join(self.dir, f"{self.role}_v{self.s['version']}.jsonl")
            prev = self.s.get("dataset")
            with open(data, "w", encoding="utf-8") as fh:
                if prev and os.path.exists(prev):
                    for line in open(prev, encoding="utf-8"):
                        fh.write(line)
                for r in rows:
                    ins = r["instruction"] if r["instruction"].endswith(SUFFIX) else r["instruction"] + SUFFIX
                    fh.write(json.dumps({"instruction": ins, "response": r["response"]}, ensure_ascii=False) + "\n")
            import adaption
            c = adaption.Adaption(timeout=300)
            ds = c.datasets.upload_file(data, name=f"agi-autodistill-{self.role}-v{self.s['version']}",
                                        processing_mode="raw",
                                        column_mapping={"prompt": "instruction", "completion": "response"})
            c.datasets.wait_for_completion(ds.dataset_id)
            run = c.autoscientist.create(dataset_id=ds.dataset_id, model=self.base, training_method="instruction",
                                         max_iterations=self.iterations, idempotency_key=f"autodistill-{ds.dataset_id}")
            self.s["consumed"].update({k: self.s["version"] for k in keys})
            self.s.update(phase="training", run_id=run.id, dataset=data, families=sorted(fams))
            self._log(f"idle -> training: v{self.s['version']} on {sum(1 for _ in open(data))} rows, run {run.id}")
        elif ph == "training":
            import adaption
            run = adaption.Adaption(timeout=120).autoscientist.get(self.s["run_id"])
            if run.status in ("pending", "running"):
                self._log(f"training: {run.status}, iterations {run.iterations_completed}")
            elif run.status == "succeeded" and run.download_available and os.environ.get("AUTODISTILL_DELEGATE"):
                # CI: evaluate in parallel via the adapter-eval workflow instead of serially here
                champ = self.registry.champion(self.role)
                fams = sorted(set(self.s["families"]) | families_in(self.s["dataset"]))
                _gh("POST", "/actions/workflows/adapter-eval.yml/dispatches",
                    {"ref": os.environ.get("GITHUB_REF_NAME", "main"),
                     "inputs": {"candidate_run": self.s["run_id"], "champion_run": (champ or {}).get("run_id") or "",
                                "families": json.dumps(fams), "pr_number": ""}})
                self.s.update(phase="awaiting_eval", families=fams, win_rate=run.best_win_rate)
                self._log(f"training -> awaiting_eval: dispatched adapter-eval for {self.s['run_id']} on {len(fams)} families")
            elif run.status == "succeeded" and run.download_available:
                from distill import download
                dest = os.path.join(self.dir, f"{self.role}_v{self.s['version']}_ckpt")
                download(self.s["run_id"], dest)
                ts = os.path.join(dest, "trainer_state.json")
                train_info = {k: json.load(open(ts)).get(k) for k in ("epoch", "global_step")} if os.path.exists(ts) else {}
                self.s.update(phase="evaluating", candidate=dest, win_rate=run.best_win_rate, train_info=train_info)
                self._log(f"training -> evaluating: {dest} (win rate {run.best_win_rate}, {train_info})")
            else:
                self.s["phase"] = "idle"
                self._log(f"training failed: {run.status} {run.error}")
        elif ph == "awaiting_eval":
            runs = _gh("GET", "/actions/workflows/adapter-eval.yml/runs?per_page=30")["workflow_runs"]
            mine = [r for r in runs if self.s["run_id"] in (r.get("display_title") or "")]
            if not mine or mine[0]["status"] != "completed":
                self._log(f"awaiting_eval: {mine[0]['status'] if mine else 'not started yet'}")
            elif mine[0]["conclusion"] != "success":
                self.s["phase"] = "idle"
                self._log(f"awaiting_eval: adapter-eval {mine[0]['conclusion']}; back to idle")
            else:
                arts = _gh("GET", f"/actions/runs/{mine[0]['id']}/artifacts")["artifacts"]
                dec = json.loads(_download_artifact(next(a["id"] for a in arts if a["name"] == "decision"))["decision.json"])
                champ = self.registry.champion(self.role)
                if champ:
                    champ["metrics"] = dec["champion_metrics"]
                cand = {"name": f"{self.role}-v{self.s['version']}", "path": None, "run_id": self.s["run_id"],
                        "metrics": dec["candidate_metrics"], "wrong": 0}
                if not champ:
                    cand["baseline"] = dec["champion_metrics"]       # champion_run empty -> base model
                ok, why = self.registry.propose(self.role, cand, "mean_test")
                self.s["phase"] = "idle"
                self._log(f"awaiting_eval -> idle: {cand['name']} {'PROMOTED' if ok else 'rejected'}: {why} "
                          f"(adapter-eval run {mine[0]['id']})")
        elif ph == "evaluating":
            from distill import evaluate
            # every family present in the training set gets a held-out suite
            fams = sorted(set(self.s["families"]) | families_in(self.s["dataset"]))
            self.s["families"] = fams
            champ = self.registry.champion(self.role)
            if champ and not os.path.exists(os.path.join(champ.get("path") or "", "adapter_model.safetensors")):
                if not champ.get("run_id"):
                    raise RuntimeError("champion adapter missing locally and no run_id to download it")
                from distill import download
                champ["path"] = os.path.join(self.dir, f"champion_{champ['run_id'][:8]}")
                download(champ["run_id"], champ["path"])     # e.g. a fresh CI runner
                self.registry.save()
            cand = evaluate(self.base, self.s["candidate"], self.n_eval, None, fams)
            if champ:
                missing = [f for f in fams if f"{f}/test" not in champ["metrics"]]
                if missing:
                    champ["metrics"].update(evaluate(self.base, champ["path"], self.n_eval, None, missing))
                    self.registry.save()
            base_metrics = None if champ else evaluate(self.base, None, self.n_eval, None, fams)
            mean = lambda d: sum(v for k, v in d.items() if k.endswith("/test")) / max(1, sum(k.endswith("/test") for k in d))
            cand["mean_test"] = mean(cand)
            if champ:
                champ["metrics"]["mean_test"] = mean({k: v for k, v in champ["metrics"].items() if k.split("/")[0] in fams})
            candidate = {"name": f"{self.role}-v{self.s['version']}", "path": self.s["candidate"],
                         "run_id": self.s.get("run_id"), "metrics": cand, "wrong": 0}
            if base_metrics:
                base_metrics["mean_test"] = mean(base_metrics)
                candidate["baseline"] = base_metrics
            ok, why = self.registry.propose(self.role, candidate, "mean_test")
            self.s["phase"] = "idle"
            self._log(f"evaluating -> idle: {candidate['name']} {'PROMOTED' if ok else 'rejected'}: {why}")
        return self.save()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tick", "status", "retrain"])
    ap.add_argument("--role", default="answerer")
    ap.add_argument("--traces", nargs="*", default=[])
    ap.add_argument("--state", default=os.path.join(ROOT, "state", "autodistill"))
    ap.add_argument("--registry", default=os.path.join(ROOT, "state", "adapters", "registry.json"))
    ap.add_argument("--min-new-rows", type=int, default=300)
    ap.add_argument("--n-eval", type=int, default=20)
    a = ap.parse_args()
    register_known_families()
    ad = AutoDistill(a.role, a.state, a.registry, min_new_rows=a.min_new_rows, n_eval=a.n_eval)
    if a.cmd == "status":
        print(json.dumps({k: v for k, v in ad.s.items() if k != "consumed"}, indent=2))
        return 0
    if a.cmd == "retrain":
        ad.retrain()
        return 0
    files = [f for pat in a.traces for f in glob.glob(pat)]
    ad.tick(files)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
