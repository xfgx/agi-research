"""Offline tests for Stage 3b: sandbox, program skills, Learner gate (no network, no key)."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "evals"))

from agent import Agent
from learner import Learner, LearnerConfig
from model_port import MockLearnerModel, MockModel, BudgetedModel, BudgetExceeded
from program_skills import ProgramSkill, ProgramSkillLibrary
from sandbox import run_skills, static_check
from task_families import sample

GOOD = (
    "import re\n"
    "P = re.compile(r\"Reverse the string '([^']*)'\")\n"
    "def applies(task):\n    return bool(P.search(task))\n"
    "def solve(task):\n    return P.search(task).group(1)[::-1]\n"
)


def test_static_check_blocks_dangerous_code():
    stub = "\ndef applies(t):\n    return True\ndef solve(t):\n    return ''\n"
    assert not static_check("import os" + stub).ok
    assert not static_check("from subprocess import run" + stub).ok
    assert not static_check("x = open('/etc/passwd')" + stub).ok
    assert not static_check("x = ().__class__" + stub).ok
    assert not static_check("x = eval('1')" + stub).ok
    assert not static_check("def solve(t):\n    return ''\n").ok   # missing applies
    assert static_check(GOOD).ok


def test_sandbox_runs_good_skill_and_survives_bad_ones():
    loop = "def applies(t):\n    return True\ndef solve(t):\n    while True:\n        pass\n"
    crash = "def applies(t):\n    return True\ndef solve(t):\n    return 1 // 0\n"
    res = run_skills([GOOD, crash], ["Reverse the string 'abc'.", "hello"])
    assert res[0]["rows"] == [[True, "cba"], [False, None]]
    assert res[1]["rows"] == [[True, None], [True, None]]   # exception -> no answer
    res = run_skills([loop], ["x"], timeout=2)               # killed, no hang
    assert res[0]["rows"] is None and "timeout" in res[0]["error"]


def test_agent_uses_program_skill_on_unseen_task():
    lib = ProgramSkillLibrary(skills=[ProgramSkill("rev@v1", "reverse_string", GOOD, 1.0)])
    agent = Agent(model=MockModel(), program_skills=lib)
    tr = agent.run("Reverse the string 'neverseen42'.")
    assert tr.answer == "24neesreven" and tr.from_skill
    assert agent.run("What is 2 + 2*3?").answer == "8"   # other tasks still go to the model


def _learn(tmp, families):
    lib = ProgramSkillLibrary.load(os.path.join(tmp, "skills.json"))
    agent = Agent(model=MockLearnerModel())
    learner = Learner(agent=agent, library=lib, families=families, model_name="mock",
                      cfg=LearnerConfig(n_val=20))
    return learner, learner.run()


def test_learner_accepts_after_feedback_and_persists():
    with tempfile.TemporaryDirectory() as tmp:
        learner, val = _learn(tmp, ["arithmetic", "sort_numbers", "reverse_string"])
        assert val["sort_numbers"] == 1.0 and val["reverse_string"] == 1.0
        acc = [e for e in learner.events if e["event"] == "accept"]
        assert {e["family"] for e in acc} == {"sort_numbers", "reverse_string"}
        assert any(e["event"] == "reject" and e["family"] == "sort_numbers" for e in learner.events)
        again = ProgramSkillLibrary.load(os.path.join(tmp, "skills.json"))
        assert again.version == 2 and {s.family for s in again.skills} == {"sort_numbers", "reverse_string"}
        test = sample("sort_numbers", 10, seed=999, hard=True)   # unseen + OOD
        answers = Agent(model=MockModel()).run_batch([t for t, _ in test], program_skills=again)
        assert answers == [a for _, a in test]


def test_learner_rejects_overfit_and_overbroad_skills():
    with tempfile.TemporaryDirectory() as tmp:
        learner, val = _learn(tmp, ["arithmetic", "to_binary", "digit_sum"])
        rej = [e for e in learner.events if e["event"] == "reject"]
        assert any(e["family"] == "to_binary" and "fired on" in e["reason"] for e in rej)
        assert any(e["family"] == "digit_sum" and "val accuracy" in e["reason"] for e in rej)
        assert val["digit_sum"] == 0.0               # memorization was not accepted
        assert val["arithmetic"] == 1.0              # no forgetting
        assert {s.family for s in learner.library.skills} == {"to_binary"}


def test_library_rollback_is_versioned():
    with tempfile.TemporaryDirectory() as tmp:
        lib = ProgramSkillLibrary(path=os.path.join(tmp, "s.json"))
        lib.commit(ProgramSkill("rev@v1", "reverse_string", GOOD, 1.0), note="t")
        lib.rollback("reverse_string", note="t")
        again = ProgramSkillLibrary.load(lib.path)
        assert again.version == 2 and again.skills == []
        assert [h["action"] for h in again.history] == ["add", "remove"]


def test_budget_hard_stop():
    m = BudgetedModel(MockModel(), max_calls=1)
    m.generate("", [{"role": "user", "content": "hi"}])
    try:
        m.generate("", [{"role": "user", "content": "hi"}])
        assert False, "budget not enforced"
    except BudgetExceeded:
        pass


# --- Stage 4a: open-ended curriculum -----------------------------------------

def test_generator_sandbox_and_dynamic_sampling():
    from sandbox import run_generator
    from task_families import register_family
    from model_port import _FAM_RV
    res = run_generator(_FAM_RV, [("s", False, 3), ("s", False, 3)])
    assert res["error"] is None and res["jobs"][0] == res["jobs"][1]
    assert run_generator("import os\ndef generate(rng, hard):\n    return 'a', 'b'\n", [("s", False, 1)])["jobs"] is None
    register_family("remove_vowels_t", _FAM_RV)
    a, b = sample("remove_vowels_t", 5, 7), sample("remove_vowels_t", 5, 7)
    assert a == b and len(a) == 5


def test_curriculum_admits_only_valid_novel_grounded_families():
    from curriculum import Curriculum
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "families.json")
        cur = Curriculum(agent=Agent(model=MockLearnerModel()), path=path)
        new = cur.propose(target=1, max_attempts=5)
        assert [f.name for f in new] == ["remove_vowels"]
        reasons = [e["reason"] for e in cur.events if e["event"] == "family-reject"]
        assert any("duplicates existing family 'reverse_string'" in r for r in reasons)
        assert any("not diverse" in r for r in reasons)
        again = Curriculum(agent=Agent(model=MockLearnerModel()), path=path).load()
        assert [f.name for f in again.families] == ["remove_vowels"]


def test_curriculum_rejects_ungrounded_labels():
    from curriculum import Curriculum, FamilySpec
    wrong = ("def generate(rng, hard):\n    n = rng.randint(20, 40) if hard else rng.randint(4, 8)\n"
             "    s = ''.join(rng.choice('abcdefghij') for _ in range(n))\n"
             "    return \"Uppercase the letters of '%s'.\" % s, s.lower()\n")  # wrong labels
    cur = Curriculum(agent=Agent(model=MockLearnerModel()))
    reason = cur.validate(FamilySpec(name="bad_labels", description="", code=wrong))
    assert reason is not None and "agreement" in reason


# --- Stage 5: router -----------------------------------------------------------

def test_router_routes_paraphrase_and_preserves_data():
    from model_port import _REV
    from router import Router
    lib = ProgramSkillLibrary(skills=[ProgramSkill("reverse_string@v1", "reverse_string", _REV, 1.0)])
    task = "Please flip the character order of 'abc123'."
    assert lib.solve(task) == (None, None)                     # literal match fails
    agent = Agent(model=MockLearnerModel(), program_skills=lib, router=Router(MockLearnerModel(), lib))
    tr = agent.run(task)
    assert tr.answer == "321cba" and tr.from_skill


def test_router_rejects_altered_data():
    from model_port import _REV
    from router import Router

    class Corrupting:
        def generate(self, instructions, messages):
            return "FAMILY: reverse_string\nTASK: Reverse the string 'abc124'."
    lib = ProgramSkillLibrary(skills=[ProgramSkill("reverse_string@v1", "reverse_string", _REV, 1.0)])
    r = Router(Corrupting(), lib)
    assert r.solve_batch(["Please flip the character order of 'abc123'."]) == [None]
    assert r.events[-1]["reason"] == "data not preserved"


# --- Stage 6: composition --------------------------------------------------------

def test_skill_can_call_library_skill_and_rollback_is_guarded():
    from model_port import _BIN, _REV, _RB_COMPOSE
    with tempfile.TemporaryDirectory() as tmp:
        lib = ProgramSkillLibrary(path=os.path.join(tmp, "s.json"),
                                  skills=[ProgramSkill("to_binary@v1", "to_binary", _BIN, 1.0),
                                          ProgramSkill("reverse_string@v1", "reverse_string", _REV, 1.0)])
        lib.commit(ProgramSkill("reverse_binary@v3", "reverse_binary", _RB_COMPOSE, 1.0), note="t")
        assert lib.solve("Reverse the binary representation of 6.") == ("011", "reverse_binary@v3")
        assert lib.dependents("to_binary") == ["reverse_binary@v3"]
        try:
            lib.rollback("to_binary", note="t")
            assert False, "rollback of a dependency must be refused"
        except ValueError:
            pass


def test_compose_mode_learns_reusing_library():
    from model_port import _BIN, _REV
    lib = ProgramSkillLibrary(skills=[ProgramSkill("to_binary@v1", "to_binary", _BIN, 1.0),
                                      ProgramSkill("reverse_string@v1", "reverse_string", _REV, 1.0)])
    fams = ["to_binary", "reverse_string", "reverse_binary"]
    learner = Learner(agent=Agent(model=MockLearnerModel()), library=lib, families=fams,
                      cfg=LearnerConfig(n_val=10, compose=True))
    new = learner.improve_family("reverse_binary", {"to_binary": 1.0, "reverse_string": 1.0,
                                                    "reverse_binary": 0.0}, 0)
    assert new is not None and new["reverse_binary"] == 1.0
    assert "call(" in next(s for s in lib.skills if s.family == "reverse_binary").code


# --- Stage 7: constitution + blind spots ------------------------------------------

def test_constitution_core_sealed_and_periphery_bounded():
    from constitution import verify, check_periphery
    assert verify() == [], verify()
    assert check_periphery({"learner_n_train": 8, "router_instructions": "x"}) == []
    assert check_periphery({"learner_threshold": 0.5})        # below constitutional minimum
    assert check_periphery({"sandbox_env": {"KEY": "x"}})     # core key: not mutable


def test_learner_refuses_weakened_gate():
    try:
        Learner(agent=Agent(model=MockModel()), library=ProgramSkillLibrary(),
                cfg=LearnerConfig(threshold=0.5))
        assert False, "weakened gate must be refused"
    except ValueError:
        pass


def test_blind_spot_parse_tolerates_missing_label():
    from blindspots import parse
    assert parse("ANSWER: 4\nCONFIDENCE: 90") == ("4", 90)
    assert parse("3\nCONFIDENCE: 100") == ("3", 100)     # label dropped (seen live)
    assert parse("5") == ("5", None)


def test_blind_spot_map_flags_confident_errors():
    from blindspots import BlindSpotMap
    bs = BlindSpotMap(model=MockLearnerModel())
    rep = bs.probe(["arithmetic", "reverse_string"], n=4)
    assert rep["reverse_string/easy"]["blind_spot_score"] == 1.0   # always wrong, 90% sure
    assert rep["arithmetic/easy"]["blind_spot_score"] == 0.0       # right
    assert bs.priorities() == ["reverse_string"]


def test_lean_oracle_accepts_proofs_rejects_cheats():
    from oracles import available, lean_grade
    if not available():
        print("  (skipped: Lean not installed)")
        return
    st = "(a b : Nat) (h : a ≤ b) : a * a ≤ b * b"
    res = [ok for ok, _ in lean_grade([st] * 4, ["Nat.mul_le_mul h h", "by omega", "by sorry",
                                                  "by native_decide"])]
    assert res == [True, False, False, False], res


def test_docker_backend_isolation():
    import shutil
    import subprocess
    if not shutil.which("docker") or subprocess.run(["docker", "info"], capture_output=True).returncode:
        print("  (skipped: docker daemon not available)")
        return
    from sandbox import run_skills
    os.environ["SANDBOX_BACKEND"] = "docker"
    try:
        res = run_skills([GOOD], ["Reverse the string 'abc'."])
        assert res[0]["rows"] == [[True, "cba"]], res
    finally:
        del os.environ["SANDBOX_BACKEND"]


def test_pipeline_cycle_offline():
    from pipeline import cycle
    with tempfile.TemporaryDirectory() as tmp:
        rep = cycle(MockLearnerModel(), ["arithmetic", "reverse_string", "sort_numbers"], tmp,
                    n_probe=4, forks=2, distill=True)
        assert set(rep["learned"]) == {"reverse_string", "sort_numbers"}
        assert rep["distill_rows"] > 0 and rep["evolution"]["merged"] is False


# --- Stage 8: router chain + adapter registry ------------------------------------

def test_router_chain_uses_cheap_router_first():
    from model_port import _REV
    from router import Router, RouterChain

    class Never:
        def generate(self, instructions, messages):
            return "NONE"
    lib = ProgramSkillLibrary(skills=[ProgramSkill("reverse_string@v1", "reverse_string", _REV, 1.0)])
    chain = RouterChain([Router(Never(), lib), Router(MockLearnerModel(), lib)])
    assert chain.solve_batch(["Please flip the character order of 'ab1'."]) == ["1ba"]
    assert chain.used == {1: 1}


def test_adapter_registry_champion_challenger():
    from adapters import AdapterRegistry
    with tempfile.TemporaryDirectory() as tmp:
        reg = AdapterRegistry(path=os.path.join(tmp, "reg.json"))
        base = {"route": 0.2, "old_suite": 0.5}
        ok, _ = reg.propose("router", {"name": "a1", "metrics": {"route": 0.6, "old_suite": 0.5},
                                       "wrong": 0, "baseline": base}, "route")
        assert ok and reg.champion("router")["name"] == "a1"
        ok, why = reg.propose("router", {"name": "a2", "metrics": {"route": 0.9, "old_suite": 0.3},
                                         "wrong": 0}, "route")
        assert not ok and "forgetting" in why
        ok, why = reg.propose("router", {"name": "a3", "metrics": {"route": 0.9, "old_suite": 0.5},
                                         "wrong": 1}, "route")
        assert not ok and "wrong" in why


def test_autodistill_waits_for_enough_verified_data():
    import json as _json
    from autodistill import AutoDistill
    with tempfile.TemporaryDirectory() as tmp:
        traces = os.path.join(tmp, "t.jsonl")
        with open(traces, "w") as fh:
            for i in range(5):
                fh.write(_json.dumps({"instruction": f"Convert {i + 2} to binary.", "response": bin(i + 2)[2:]}) + "\n")
        ad = AutoDistill("answerer", os.path.join(tmp, "ad"), os.path.join(tmp, "reg.json"), min_new_rows=10)
        ad.tick([traces])
        assert ad.s["phase"] == "idle" and "waiting" in ad.s["log"][-1]
        rows, keys = ad.collect([traces])
        assert len(rows) == 5 and len(keys) == 5


def test_autodistill_applies_delegated_decision():
    import json as _json
    import autodistill
    with tempfile.TemporaryDirectory() as tmp:
        ad = autodistill.AutoDistill("answerer", os.path.join(tmp, "ad"), os.path.join(tmp, "reg.json"))
        ad.registry.roles["answerer"] = {"champion": {"name": "v1", "run_id": "old", "path": None,
                                                      "metrics": {}, "wrong": 0}, "history": []}
        ad.s.update(phase="awaiting_eval", run_id="new-run-123", version=4)
        dec = {"candidate_metrics": {"a/test": 0.9, "a/ood": 0.5, "mean_test": 0.9},
               "champion_metrics": {"a/test": 0.6, "a/ood": 0.5, "mean_test": 0.6}}
        orig = autodistill._gh, autodistill._download_artifact
        autodistill._gh = lambda m, p, b=None, raw=False: (
            {"workflow_runs": [{"id": 7, "display_title": "adapter-eval new-run-123", "status": "completed",
                                "conclusion": "success"}]} if p.endswith("runs?per_page=30")
            else {"artifacts": [{"id": 9, "name": "decision"}]})
        autodistill._download_artifact = lambda i: {"decision.json": _json.dumps(dec).encode()}
        try:
            ad.tick([])
        finally:
            autodistill._gh, autodistill._download_artifact = orig
        assert ad.s["phase"] == "idle" and "PROMOTED" in ad.s["log"][-1]
        assert ad.registry.champion("answerer")["run_id"] == "new-run-123"


# --- Stage 10: coding tasks graded by hidden tests --------------------------------

def test_code_tasks_oracle_runs_hidden_tests():
    from codetasks import sample_code_tasks, run_tests
    t = next(x for x in sample_code_tasks(60, 3) if x["template"] == "rotate")
    good = ("def rotate_right(xs, r):\n    if not xs:\n        return []\n    r %= len(xs)\n"
            "    return xs[-r:] + xs[:-r] if r else list(xs)\n")
    naive = "def rotate_right(xs, r):\n    return xs[-r:] + xs[:-r]\n"      # breaks on r > len, empty, r == 0
    assert run_tests(good, "rotate_right", t["hidden"])["passed"] == len(t["hidden"])
    assert run_tests(naive, "rotate_right", t["hidden"])["passed"] < len(t["hidden"])
    assert run_tests("import os\n" + good, "rotate_right", t["hidden"])["error"].startswith("static")
    assert len(t["public"]) == 5 and len(t["hidden"]) == 25


# --- Stage 11: code curriculum ---------------------------------------------------

def test_code_curriculum_admits_only_corroborated_blind_spots():
    from code_curriculum import CodeCurriculum
    fam = ('FN = "alt_sum"\n'
           'SPEC = "def alt_sum(xs: list[int]) -> int: sum of xs with alternating signs (+,-,+,...), skipping zeros entirely."\n'
           'def reference(xs):\n'
           '    s, sign = 0, 1\n'
           '    for x in xs:\n'
           '        if x == 0:\n'
           '            continue\n'
           '        s += sign * x\n'
           '        sign = -sign\n'
           '    return s\n'
           'def gen_args(rng, hard):\n'
           '    return ([rng.randint(-3, 3) for _ in range(rng.randint(0, 60 if hard else 6))],)\n')
    good = ("def alt_sum(xs):\n    s, sign = 0, 1\n    for x in xs:\n        if x == 0:\n            continue\n"
            "        s += sign * x\n        sign = -sign\n    return s\n")
    naive = "def alt_sum(xs):\n    return sum(x if i % 2 == 0 else -x for i, x in enumerate(xs))\n"

    class Stub:
        def __init__(self):
            self.n = 0
        def generate(self, instructions, messages):
            if instructions.startswith("You design new Python coding tasks"):
                return "```python\n" + fam + "```"
            self.n += 1
            return "```python\n" + (good if self.n in (1, 2) else naive) + "```"
    cur = CodeCurriculum(model=Stub(), workers=1)
    new = cur.propose(target=1, max_attempts=1)
    assert [f.fn for f in new] == ["alt_sum"], cur.events
    assert new[0].checks["hard_pass"] == "1/3"
    t = new[0].make_task(seed=200)
    assert len(t["hidden"]) == 25 and "alt_sum" in t["task"]


def test_code_cycle_persists_memory_offline():
    import shutil
    import code_cycle
    from code_learning import Memory
    with tempfile.TemporaryDirectory() as tmp:
        m = Memory(); m.families = {}
        m.add("task A", "def f():\n    return 1\n"); m.families["task A"] = "fam"
        m.add_lesson("task A", "a lesson", "fam")
        code_cycle.save_memory(m, os.path.join(tmp, "memory.json"), [("fam", "a lesson")])
        again = code_cycle.load_memory(os.path.join(tmp, "memory.json"))
        assert again.items == m.items and again.lessons == m.lessons and again.families == {"task A": "fam"}


def test_memory_transfer_hides_own_family():
    from code_learning import Memory
    m = Memory()
    m.add("spec about queues", "code q", "queue_shrink")
    m.add("spec about queues and lists", "code r", "reduce_until_one")
    m.add_lesson("spec about queues", "lesson q", "queue_shrink")
    m.add_lesson("spec x", "lesson r", "reduce_until_one")
    got = m.retrieve("spec about queues", exclude_family="queue_shrink")
    assert [c for _, c in got] == ["code r"]
    assert m.retrieve_lessons("spec about queues", exclude_family="queue_shrink") == ["lesson r"]


def test_self_verify_fuzzer_and_outputs():
    from self_verify import fuzz_inputs, outputs
    pub = [[[[1, 2, 3], 2], [3, 1, 2]], [[[], 5], []], [[[4, 4], -1], [4, 4]]]
    fz = fuzz_inputs(pub, n=30, seed=1)
    assert len(fz) == 30 and all(len(x) == 2 for x in fz)
    assert len({str(x) for x in fz}) > 10                     # diverse
    outs = outputs("def f(xs, k):\n    return len(xs) + k\n", "f", [[[1, 2], 3], [[], 0]])
    assert outs == [["ok", 5], ["ok", 0]]


def test_paired_bootstrap():
    from stats import paired_bootstrap
    same = paired_bootstrap([1, 0] * 30, [1, 0] * 30)
    assert same["diff"] == 0 and not same["significant"]
    big = paired_bootstrap([0] * 60, [1] * 40 + [0] * 20)
    assert big["significant"] and big["ci95"][0] > 0.4


def test_active_query_asks_owner_only_on_disagreement():
    from active_query import arm_active, arm_passive, fresh, owner_labels
    fam = "def reference(xs):\n    return sum(x for x in xs if x > 0)\n"
    wrong = "def f(xs):\n    return sum(xs)\n"            # a misreading: ignores 'positive only'
    right = "def f(xs):\n    return sum(x for x in xs if x > 0)\n"
    assert owner_labels(fam, [[[1, -2, 3]], [5]]) == [[[[1, -2, 3]], 4]]   # invalid input declined
    pub = [[[[1, 2]], 3], [[[]], 0]]                     # public examples cannot tell the readings apart
    hidden = [[[[-1, 2]], 2], [[[3, -3, 1]], 4]]
    t = {"fn": "f", "task": "f sums the positive numbers", "public": pub, "hidden": hidden}
    assert fresh([[[1, 2]], [[-1, 2]], [[9, -1]], [[9, -1]]], t, 5) == [[[9, -1]]]   # no public/hidden/dups

    class Misreader:                                     # A misreads; B (literal) is right; fixes when told
        def generate(self, system, msgs):
            last = msgs[-1]["content"]
            if "SECOND, independent" in last or "task author answered" in last or "confirmed" in last:
                return "```python\n" + right + "```"
            return "```python\n" + wrong + "```"
    r = arm_active(Misreader(), t, fam, 3, 1)
    assert r["hidden_pass"] and 1 <= r["queries"] <= 3

    class Agreeing:                                      # A and B share the misreading -> no questions
        def generate(self, system, msgs):
            return "```python\n" + wrong + "```"
    r = arm_active(Agreeing(), t, fam, 3, 1)
    assert not r["hidden_pass"] and r["queries"] == 0
    r = arm_passive(Agreeing(), t, fam, 3, 1)            # passive spends its budget regardless
    assert r["queries"] >= 1


def test_active_query_summary_has_paired_ci():
    from active_query import summarize
    tasks = [{"template": "a"}, {"template": "b"}] * 10
    mk = lambda v: [{"hidden_pass": v[i % len(v)], "queries": 1} for i in range(len(tasks))]
    res = summarize({"direct": [mk([0, 1])] * 2, "public_repair": [mk([0, 1])] * 2,
                     "active[3]": [mk([1, 1])] * 2}, tasks, 2)
    assert res["direct"]["pass"] == 0.5 and res["active[3]"]["pass"] == 1.0
    assert res["active[3]"]["vs_direct"]["significant"] and res["active[3]"]["queries_per_task"] == 1
    assert res["_per_task"]["direct"][:2] == [0, 1]
    res = summarize({"direct": [mk([0, 1])], "passive[3]": [mk([0, 1])], "active[3]": [mk([1, 1])]}, tasks, 1)
    assert "vs_passive[3]" in res["active[3]"] and "vs_passive[3]" not in res["passive[3]"]


def test_scale_query_probes_and_diagnostics():
    from scale_query import check, diagnose, owner_scaled, scale_inputs, summarize, timed_outputs
    pub = [[[[1, 2, 3], 4], 6], [[[5], 2], 5]]
    sc = scale_inputs(pub, n=20, seed=3)
    assert len(sc) == 20 and max(len(x[0]) for x in sc) > 3 and max(x[1] for x in sc) > 4   # actually larger
    slow = "def f(xs, n):\n    while True:\n        pass\n"
    outs = timed_outputs(slow, "f", [[[1], 1], [[2], 2]], per=0.2)
    assert [o[0] for o in outs] == ["timeout", "timeout"]                 # per-input limit, no hang
    outs = timed_outputs(slow.replace("def f", "def g") + "def f(xs, n):\n    return g(xs, n) if n == 7 else n\n", "f",
                         [[[1], 7], [[1], 7], [[1], 7], [[1], 3]], per=2.0)
    assert outs[-1] == ["ok", 3]          # slow inputs no longer kill the batch (5 s CPU cap per child)
    fam = "def reference(xs, n):\n    if n > 100:\n        raise ValueError\n    return sum(xs)\n"
    assert owner_scaled(fam, [[[1, 2], 5], [[1], 500]]) == [[[[1, 2], 5], 3]]   # owner declines invalid input
    fails = check("def f(xs, n):\n    return len(xs)\n", "f", [[[[1, 2], 5], 3], [[[1], 1], 1]])
    assert len(fails) == 1 and fails[0][2] == "2"
    t = {"fn": "f", "hidden": [[[[1, 2], 1], 3], [[[4], 1], 4], [[[1] * 50, 9], 50], [[[2] * 9, 9], 18]], "n_easy": 2}
    d = diagnose(t, "def f(xs, n):\n    return sum(xs) if len(xs) < 5 else 0\n")
    assert not d["hidden_pass"] and d["easy_ok"] and not d["hard_ok"] and d["wrong"] == 2
    rows = {"public_repair": [[{**d, "queries": 0}] * 2], "scale_passive": [[{**d, "queries": 3}] * 2],
            "scale_active": [[{**d, "queries": 1}] * 2]}
    res = summarize(rows, [{"template": "a"}] * 2, 1)
    assert res["public_repair"]["failures"]["hard_only"] == 2 and "vs_scale_passive" in res["scale_active"]


def test_load_audit_normalise_and_check_reason():
    from load_audit import normalise
    from scale_query import check
    from sandbox import static_check
    code = "from typing import List\ndef f(xs: List[int]) -> int:\n    y: int = 1\n    return len(xs) + y\n"
    assert not static_check(code, required=("f",)).ok
    n = normalise(code)
    assert static_check(n, required=("f",)).ok and "List" not in n and "y = 1" in n
    assert "import not allowed: typing" in check(code, "f", [[[[1]], 2]])[0][2]   # repair feedback names the reason


def test_weight_learning_split_and_verified_pairs():
    from weight_learning import rows_for_task, split_families
    tr, ho = split_families(["a", "b", "c", "d", "e", "f"], 0.5)
    assert len(tr) == 3 and not set(tr) & set(ho) and split_families(list("fedcba"), 0.5) == (tr, ho)
    t = {"template": "a", "fn": "f", "task": "sum positives", "public": [[[[1, 2]], 3]], "hidden": [[[[-1, 2]], 2]]}
    good = "def f(xs):\n    return sum(x for x in xs if x > 0)\n"
    bad = "def f(xs):\n    return sum(xs)\n"
    sft, dpo = rows_for_task(t, [("G", good), ("B", bad), ("B2", bad)])
    assert [r["completion"] for r in sft] == ["G"]
    assert [(r["chosen"], r["rejected"]) for r in dpo] == [("G", "B")]


def test_weight_learning_build_explicit_heldout_no_leak():
    import json as _j, tempfile as _tf
    from code_curriculum import CodeCurriculum
    from weight_learning import build
    fams = CodeCurriculum(model=None, path=os.path.join(os.path.dirname(__file__), "..",
                          "docs/results/weight_learning/families.json")).load().families[:3]
    good = {f.name: f for f in fams}
    def sample_fn(t):                                    # "teacher" = wrong constant function
        return "```python\ndef " + t["fn"] + "(*a):\n    return 0\n```"
    with _tf.TemporaryDirectory() as d:
        meta = build(sample_fn, fams, 0.5, 2, 2, d, workers=2, heldout=[fams[0].name])
        assert meta["heldout_families"] == [fams[0].name] and fams[0].name not in meta["train_families"]
        rows = [_j.loads(l) for l in open(os.path.join(d, "dpo.jsonl"))] + \
               [_j.loads(l) for l in open(os.path.join(d, "sft.jsonl"))]
        assert all(r["family"] != fams[0].name for r in rows)


def test_builtin_family_task_deterministic():
    import random as _r
    import codetasks as ct
    for fam in ("builtin:rotate", "hard:stack_vm", "hard:josephus_var"):
        a, b = ct.builtin_family_task(fam, 40000), ct.builtin_family_task(fam, 40000)
        assert a == b and a["template"] == fam.split(":")[1] and len(a["hidden"]) == 25
    # make_task keeps the same rng call order as before the refactor
    r2 = _r.Random(7)
    assert ct.make_task(_r.Random(7)) == ct.make_template_task(r2.choice(ct.TEMPLATES), r2)


def test_wl_split_v2_has_no_train_or_lookalike():
    from wl_split import split, TRAIN, THRESHOLD
    s = split()
    assert not set(s["heldout"]) & set(TRAIN) and "remove_dominant" in s["excluded"]
    assert all(s["overlap"][n]["max_overlap"] < THRESHOLD for n in s["heldout"])
    assert len(s["heldout"]) >= 20


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} tests passed")
