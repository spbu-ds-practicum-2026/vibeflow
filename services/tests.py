import argparse
import json
import os
import subprocess
import sys
import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

from PIL import Image, ImageDraw
from fastapi import HTTPException
import numpy as np
import cv2
import storage_agent as agent
from storage_agent import Raft
from master import DB, validate
from worker import Pipeline, grid, preview, COLORS, png, decode, analyze_contour, make_object, draw_objects, detect_comet_candidates, detect_galaxies, detect_large_galaxy, in_galaxy_halo
from common import ANALYSIS_VERSION, Client, AGENTS, request, parallel, sha, client, get, missing, BUCKET, results, RESULTS

ROOT = Path(__file__).resolve().parent
FIX = ROOT / "fixtures"
API = Client()
ENV = dict(os.environ, DEMO_MODE="1", COMPOSE_PROJECT_NAME="interstellar", AGENT_STOP_GRACE_PERIOD="1s")

def generate_fixtures(directory=FIX, overwrite=True):
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    for name, center, color in [("A", (160,80),245), ("B",(350,365),215), ("C",(450,120),235)]:
        path = directory / f"{name}.png"
        if path.exists() and not overwrite:
            continue
        image = Image.new("RGB",(640,640),(3,3,3))
        draw = ImageDraw.Draw(image)
        x,y = center
        draw.ellipse((x-26,y-26,x+26,y+26),fill=(color,color,color))
        image.save(path)
    path = directory / "D.png"
    if overwrite or not path.exists():
        path.write_bytes(b"\x89PNG\r\n\x1a\ncorrupted-test-data")
    path = directory / "E.png"
    if overwrite or not path.exists():
        Image.new("RGB",(640,640),(20,20,20)).save(path)

def snapshot():
    return parallel(list(AGENTS),lambda i:request(AGENTS[i]+"/status",timeout=1.5))

def copies():
    from master import DB
    db=DB()
    rows=db.query("SELECT * FROM images ORDER BY filename")
    report=[]
    for row in rows:
        key=f'{row["image_id"]}/{row["sha256"]}'
        def probe(i):
            try:
                data=get(client(f"originals-{i}:9000"),BUCKET,key)
                digest=sha(data)
                return {"state":"OK" if digest==row["sha256"] else "CORRUPT","sha256":digest}
            except Exception as e:
                return {"state":"MISSING" if missing(e) else "UNAVAILABLE","error":str(e)}
        report.append({"image_id":row["image_id"],"filename":row["filename"],
                       "status":row["status"],"expected_sha256":row["sha256"],
                       "copies":parallel([1,2,3],probe)})
    return report

def states():
    from master import DB
    db=DB()
    return {table:db.query(f"SELECT * FROM {table}") for table in ("images","jobs","tasks","attempts","outbox")}

def artifacts():
    from master import DB
    db=DB()
    data=[]
    from master import loads
    for job in db.query("SELECT job_id,result FROM jobs WHERE status='COMPLETED'"):
        outputs=loads(job["result"])
        row={"job_id":job["job_id"]}
        for kind in ("image","report"):
            key=outputs[kind]
            try:
                raw=get(results(),RESULTS,key)
                row[kind]={"key":key,"length":len(raw),"sha256":sha(raw),"state":"OK"}
                if kind=="report":
                    row[kind]["report"]=json.loads(raw)
            except Exception as e:
                row[kind]={"key":key,"state":"ERROR","error":str(e)}
        data.append(row)
    return data

def compose(*args):
    result=subprocess.run(["docker","compose",*args],cwd=ROOT,env=ENV, text=True,capture_output=True,check=True)
    return result.stdout

def cmd(*args):
    print("$ docker compose"," ".join(args),flush=True)
    compose(*args)

def verify(kind):
    return json.loads(compose("exec","-T","master","python","-m","tests","verify",kind))

def wait(label,fn,timeout=100,interval=.5):
    deadline=time.monotonic()+timeout
    last=None
    while time.monotonic()<deadline:
        try:
            last=fn()
            if last:
                print("OK:",label,flush=True)
                return last
        except Exception as e:
            last=e
        time.sleep(interval)
    raise AssertionError(f"Timeout: {label}: {last}")

def events():
    data=[]
    for line in compose("--profile", "extra", "logs", "--no-color").splitlines():
        try:
            event=json.loads(line[line.index("{"):])
            if "event" in event:
                data.append(event)
        except (ValueError,TypeError):
            pass
    return data

def workers_ready(count):
    return len({e["worker"] for e in events() if e["event"]=="WORKER_READY"})>=count

def leader(n=None):
    nodes=verify("raft")
    for s in nodes.values():
        if s["role"]=="leader" and (n is None or s["id"]==n):
            if s["commit_index"] and s["log"][s["commit_index"]-1]["term"]==s["term"]:
                return s
    return None

def rows(kind):
    return verify("states")[kind]

def image(name):
    return sha((FIX/f"{name}.png").read_bytes())

def probe(name):
    return next(x for x in verify("copies") if x["image_id"]==image(name))["copies"]

def copy_states(name,expected):
    return all(probe(name)[str(n)]["state"]==state for n,state in expected.items())

def committed(name,agents):
    states=verify("raft")
    records=[]
    for n in agents:
        s=states.get(str(n))
        if not s:
            return False
        entry=next((x for x in s["log"] if x.get("image_id")==image(name) and x["index"]<=s["commit_index"]),None)
        if not entry or entry["sha256"]!=image(name):
            return False
        records.append(entry)
    return all(r==records[0] for r in records)

def upload(name):
    r=API.upload(FIX/f"{name}.png")
    assert r["image_id"]==image(name) and r["status"]=="READY",r
    return r

def job(name,**params):
    return API.analyze(image(name),{"rows":4,"cols":4,**params})["job_id"]

def finish(j,status="COMPLETED"):
    def terminal():
        data=API.job(j)
        if data["status"] in ("COMPLETED","FAILED"):
            return data
        return None
    data=wait(f"Job {j} terminal",terminal,180)
    assert data["status"]==status,data
    if status=="COMPLETED":
        png=API.artifact(j,"image")
        raw_report=API.artifact(j,"report")
        report=json.loads(raw_report)
        assert png.startswith(b"\x89PNG") and report["job_id"]==j
        assert report.get("analysis_version")==ANALYSIS_VERSION, "Старый Worker: пересоберите контейнеры"
        folder=ROOT/"exports"/j
        folder.mkdir(parents=True,exist_ok=True)
        (folder/"image.png").write_bytes(png)
        (folder/"report.json").write_bytes(raw_report)
        return report
    return data

def verify_saved(j):
    row=next(x for x in verify("results") if x["job_id"]==j)
    folder=ROOT/"exports"/j
    for kind,name in [("image","image.png"),("report","report.json")]:
        assert row[kind]["state"]=="OK",row
        assert row[kind]["sha256"]==sha((folder/name).read_bytes()),row
    return row

def assert_error(fn,status):
    try:
        fn()
    except RuntimeError as e:
        assert str(e).startswith(f"HTTP {status}:"),str(e)
        print("Expected:",e)
        return
    raise AssertionError("Expected HTTP failure")

def reset():
    cmd("--profile","extra","down","-v","--remove-orphans")
    cmd("up","-d","--build")
    wait("agent 1 leader",lambda:leader(1),120)
    wait("three workers ready",lambda:workers_ready(3),120)

def held(j):
    return next((e for e in events() if e["event"]=="TASK_HELD" and e["task_id"].startswith(j+":")),None)

def attempt(task,token,state):
    return any(x["task_id"]==task and x["fencing_token"]==token and x["status"]==state for x in rows("attempts"))

def concurrent_workers(j,count):
    starts={}
    ends={}
    for e in events():
        if e.get("stage")!="PROCESS_CHUNK" or not e.get("task_id","").startswith(j+":"):
            continue
        key=e["task_id"],e["fencing_token"],e["worker"]
        if e["event"]=="TASK_START": starts[key]=e["ts"]
        if e["event"] in ("TASK_END","TASK_HELD"):
            ends[key]=min(ends.get(key,float("inf")),e["ts"])
    intervals=[(key,start,ends[key]) for key,start in starts.items() if key in ends]
    for _,t,_ in intervals:
        active={key for key,start,end in intervals if start<=t<=end}
        if len({key[2] for key in active})>=count and len({key[0] for key in active})>=count:
            return True
    return False

def e2e():
    reset()
    print("=== E2E 1: W=2 + Raft ===")
    cmd("stop","originals-3")
    upload("A");upload("B")
    for name in ("A","B"):
        wait(name+" replicated",lambda n=name:copy_states(n,{1:"OK",2:"OK",3:"UNAVAILABLE"}))
        wait(name+" committed on all Agents",lambda n=name:committed(n,[1,2,3]))
        row=next(x for x in rows("images") if x["image_id"]==image(name))
        assert row["status"]=="READY" and row["sha256"]==image(name) and row["raft_index"] is not None,row
        assert any(e["event"]=="WRITE_QUORUM" and e["image_id"]==image(name) and e["confirmed"]==[1,2] for e in events())
        assert any(e["event"]=="IMAGE_COMMITTED" and e["image_id"]==image(name) and e["index"]==row["raft_index"] for e in events())
    print("=== E2E 2: lease expiry and boundary ===")
    cmd("exec","-T","worker-1","touch","/tmp/demo-task-hold")
    j1=job("A",brightness=53,contrast=52)
    hold=wait("held task",lambda:held(j1),120)
    t,k=hold["task_id"],hold["fencing_token"]
    cmd("pause","worker-1")
    try:
        wait("new attempt accepted",lambda:attempt(t,k+1,"ACCEPTED"),180)
    finally:
        cmd("unpause","worker-1")
        cmd("exec","-T","worker-1","rm","-f","/tmp/demo-task-hold")
    wait("old attempt rejected",lambda:attempt(t,k,"REJECTED"))
    report=finish(j1)
    first=verify_saved(j1)
    assert report["params"]["brightness"]==53 and report["params"]["contrast"]==52
    assert report["params"]["rows"]==report["params"]["cols"]==4
    original=decode((FIX/"A.png").read_bytes())
    adjusted=preview(original,report["params"])
    assert not np.array_equal(adjusted,original)
    expected=adjusted.copy()
    draw_objects(expected,report["objects"])
    np.testing.assert_array_equal(decode((ROOT/"exports"/j1/"image.png").read_bytes()),expected)
    wait("old CHECK_LEASE denied",lambda:any(e["event"]=="CHECK_LEASE_DENIED" and e["task_id"]==t and e["fencing_token"]==k for e in events()))
    assert sorted((a["fencing_token"],a["status"]) for a in rows("attempts") if a["task_id"]==t)==[(k,"REJECTED"),(k+1,"ACCEPTED")]
    assert any(e["event"]=="READ_QUORUM" and e["agent"]==1 and e["image_id"]==image("A") and e["replies"]==[1,2] and e["valid"]==[1,2] for e in events())
    assert concurrent_workers(j1,3),"No evidence of overlapping work by 3 workers"
    assert any(e["event"]=="CLASSIFY_REGION" and e["job_id"]==j1 for e in events())
    assert len([o for o in report["objects"] if abs(o["x"]-160)<10 and abs(o["y"]-80)<10])==1
    assert copy_states("A",{1:"OK",2:"OK"})
    print("=== E2E 3: new leader without file, Read Repair ===")
    term=leader(1)["term"]
    cmd("exec","-T","storage-agent-3","touch","/tmp/demo-repair-off")
    cmd("start","originals-3")
    wait("A and B absent on Silo3",lambda:copy_states("A",{3:"MISSING"}) and copy_states("B",{3:"MISSING"}))
    cmd("stop","storage-agent-1")
    new=wait("Agent 3 leader",lambda:leader(3))
    assert new["term"]>term
    j2=job("A",brightness=55,contrast=55,noise=10)
    second_report=finish(j2)
    second=verify_saved(j2)
    assert verify_saved(j1)==first
    assert second_report["params"]!=report["params"]
    assert j1!=j2 and all(first[k]["key"]!=second[k]["key"] for k in ("image","report"))
    wait("read repair A",lambda:copy_states("A",{3:"OK"}))
    assert copy_states("B",{3:"MISSING"})
    assert any(e["event"]=="READ_REPAIR" and e["image_id"]==image("A") and e["target"]==3 and e["source"]==2 for e in events())
    assert any(e["event"]=="READ_QUORUM" and e["agent"]==3 and e["image_id"]==image("A") and e["replies"]==[2,3] for e in events())
    assert len([x for x in verify("results") if x["job_id"] in (j1,j2) and x["image"]["state"]=="OK" and x["report"]["state"]=="OK"])==2
    print("=== E2E 4: loss of quorum, recovery ===")
    cmd("stop","storage-agent-2")
    assert_error(lambda:upload("C"),503)
    assert not any(x["status"]=="READY" and x["image_id"]==image("C") for x in rows("images"))
    finish(job("A"),"FAILED")
    cmd("start","storage-agent-1","storage-agent-2")
    wait("quorum restored",leader)
    wait("C can be uploaded",lambda:upload("C"))
    assert upload("C")["image_id"]==image("C")
    assert len([x for x in rows("images") if x["image_id"]==image("C") and x["status"]=="READY"])==1
    cmd("exec","-T","storage-agent-3","rm","-f","/tmp/demo-repair-off")
    wait("B recovered on all stores without read",lambda:copy_states("B",{1:"OK",2:"OK",3:"OK"}),120)
    assert any(e["event"]=="BACKGROUND_REPAIR" and e["image_id"]==image("B") and e["agent"]==3 for e in events())
    print("=== E2E 5: invalid D and empty E ===")
    count=len(rows("jobs"))
    assert_error(lambda:upload("D"),422)
    assert len(rows("jobs"))==count
    upload("E")
    j=job("E")
    empty=finish(j)
    assert empty["objects"]==[] and empty["counts"]=={} and "не найдены" in empty["message"]
    verify_saved(j)
    np.testing.assert_array_equal(decode((ROOT/"exports"/j/"image.png").read_bytes()),preview(decode((FIX/"E.png").read_bytes()),empty["params"]))
    print("E2E: PASS")

def stale_candidate():
    for trial in range(1,4):
        reset()
        print(f"=== Integration 1: stale candidate (attempt {trial}/3) ===",flush=True)
        cmd("stop","storage-agent-3")
        saved=upload("A")
        wait("A committed Agent 1,2",lambda:committed("A",[1,2]))
        term=leader(1)["term"]
        cmd("stop","storage-agent-1")
        cmd("start","storage-agent-3")
        elected=wait("Agent 2 leader",lambda:leader(2))
        wait("A committed Agent 2,3",lambda:committed("A",[2,3]))
        log=events()
        assert not any(e["event"]=="LEADER" and e["agent"]==3 and term<e["term"]<=elected["term"] for e in log),"Stale Agent 3 was elected"
        elections=[e for e in log if e["event"]=="ELECTION" and e["agent"]==3 and term<e["term"]<elected["term"] and e["last_index"]<saved["raft_index"]]
        if elections:
            assert any(e["event"]=="VOTE" and e["agent"]==2 and e["candidate"]==3 and e["reason"]=="stale_log" and not e["granted"] and e["term"] in {x["term"] for x in elections} for e in log),"Stale election occurred but rejection was not recorded"
            print("OK: Agent 2 rejects stale Agent 3",flush=True)
            cmd("start","storage-agent-1")
            wait("A committed on all Agents",lambda:committed("A",[1,2,3]))
            return
        print("INCONCLUSIVE: Agent 2 won before Agent 3 started a stale election; repeating the same scenario from a clean demo stand",flush=True)
    raise AssertionError("Election timing did not reproduce stale candidacy in 3 attempts; no PASS")

def integration():
    stale_candidate()
    print("=== Integration 2: scale to four workers ===")
    cmd("up","-d","worker-4")
    wait("four workers ready",lambda:workers_ready(4))
    j=job("A")
    finish(j)
    assert len({e["worker"] for e in events() if e.get("task_id","").startswith(j+":") and e.get("stage")=="PROCESS_CHUNK" and e["event"]=="TASK_START"})==4
    print("=== Integration 3: Outbox and real broker redelivery ===")
    cmd("stop","rabbitmq")
    j=job("A")
    wait("unsent Outbox",lambda:any(o["task_id"].startswith(j+":") and not o["sent"] for o in rows("outbox")))
    assert any(t["job_id"]==j and t["status"]=="PENDING" for t in rows("tasks"))
    cmd("exec","-T","worker-1","touch","/tmp/demo-task-hold")
    cmd("start","rabbitmq")
    hold=wait("in-flight unacked task",lambda:held(j),180)
    t=hold["task_id"]
    cmd("stop","worker-1")
    try:
        wait("broker redelivers same task_id",lambda:any(e["event"]=="TASK_DELIVERY" and e["task_id"]==t and e["redelivered"] for e in events()),120)
        finish(j)
        accepted=[x["task_id"] for x in rows("attempts") if x["task_id"].startswith(j+":") and x["status"]=="ACCEPTED"]
        completed=[x["task_id"] for x in rows("tasks") if x["job_id"]==j and x["status"]=="COMPLETED"]
        assert sorted(accepted)==sorted(completed) and t in completed
        verify_saved(j)
        assert all(x["sent"] for x in rows("outbox") if x["task_id"].startswith(j+":"))
    finally:
        cmd("start","worker-1")
        cmd("exec","-T","worker-1","rm","-f","/tmp/demo-task-hold")
    print("Integration: PASS")

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "fixtures":
        generate_fixtures()
        print(f"Контрольные изображения: {FIX}")
        return
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        parser = argparse.ArgumentParser()
        parser.add_argument("command", choices=["raft","copies","states","results","all"])
        command = parser.parse_args(sys.argv[2:]).command
        handlers = {"raft":snapshot,"copies":copies,"states":states,"results":artifacts}
        result = handlers[command]() if command != "all" else {name:fn() for name,fn in handlers.items()}
        print(json.dumps(result,ensure_ascii=False,indent=2,default=str))
        return
    p = argparse.ArgumentParser()
    p.add_argument("--suite",choices=["e2e","integration","all"],default="all")
    p.add_argument("--reset",action="store_true",help="Разрешить удаление контейнеров и томов этого проекта")
    args = p.parse_args()
    if not args.reset:
        p.error("--reset обязателен: тесты пересоздают тома проекта.")
    generate_fixtures()
    if args.suite in ("e2e","all"):
        e2e()
    if args.suite in ("integration","all"):
        integration()

FIXTURES = None
_temp = None

def setUpModule():
    global FIXTURES, _temp
    _temp = tempfile.TemporaryDirectory()
    FIXTURES = Path(_temp.name)
    generate_fixtures(FIXTURES)

def tearDownModule():
    _temp.cleanup()

class RaftTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.nodes={}
        self.blocked=set()
        def rpc(peer,path,data):
            if peer in self.blocked:
                raise OSError("down")
            return (self.nodes[peer].vote_request if path.endswith("vote") else self.nodes[peer].append_entries)(data)
        self.rpc=rpc
        for n in (1,2,3):
            self.nodes[n]=Raft(n,Path(self.tmp.name)/f"{n}.json",rpc,demo=True)
    def tearDown(self):
        self.tmp.cleanup()
    def elect(self,n):
        node=self.nodes[n]
        node.deadline=0
        node.elect()
        return node
    def test_replication_and_majority_loss(self):
        one=self.elect(1)
        self.assertEqual(one.role,"leader")
        term=one.barrier()
        self.assertIsNotNone(term)
        index=one.propose(term,{"kind":"image","image_id":"A","sha256":"abc","key":"A/abc"})
        self.assertIsNotNone(index)
        one.round(term)
        for node in self.nodes.values():
            self.assertEqual(node.metadata()["A"]["index"],index)
        self.blocked={2,3}
        self.assertIsNone(one.barrier())
        self.assertIsNone(one.propose(term,{"kind":"image","image_id":"C"}))
        self.assertNotIn("C",one.metadata())
    def test_stale_candidate_cannot_be_elected(self):
        self.blocked={3}
        one=self.elect(1)
        term=one.barrier()
        self.assertIsNotNone(one.propose(term,{"kind":"image","image_id":"A","key":"A/a","sha256":"a"}))
        one.round(term)
        self.blocked={1}
        deadline=self.nodes[2].deadline
        three=self.elect(3)
        self.assertNotEqual(three.role,"leader")
        self.assertEqual(self.nodes[2].deadline,deadline, "Denied vote must not postpone election")
        two=self.elect(2)
        self.assertEqual(two.role,"leader")
        self.assertIsNotNone(two.barrier())
        two.round(two.term)
        self.assertIn("A",three.metadata())
        restored=Raft(3,Path(self.tmp.name)/"3.json",self.rpc,demo=True)
        self.assertEqual(restored.metadata(),three.metadata())
    def test_new_leader_with_metadata(self):
        one=self.elect(1)
        term=one.barrier()
        one.propose(term,{"kind":"image","image_id":"A","key":"A/a","sha256":"a"})
        one.round(term)
        self.blocked={1}
        three=self.elect(3)
        self.assertEqual(three.role,"leader")
        self.assertGreater(three.barrier(),term)
        self.assertIn("A",three.metadata())

class DBTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.db=DB(str(Path(self.tmp.name)/"db.sqlite"))
        self.db.init()
        self.db.image_begin("A","sha","A.png")
        self.db.image_ready("A",{"index":2,"term":1})
        self.job=self.db.new_job("A",{"rows":4,"cols":4})
        self.task=self.db.query("SELECT task_id FROM tasks")[0]["task_id"]
    def tearDown(self):
        self.tmp.cleanup()
    def test_outbox_and_fencing(self):
        self.assertEqual(len(self.db.query("SELECT * FROM outbox WHERE sent=0")),1)
        a=self.db.acquire(self.task,"worker-1")
        self.assertEqual(a["token"],1)
        self.assertEqual(self.db.acquire(self.task,"worker-2")["state"],"busy")
        with self.db.tx() as c:
            c.execute("UPDATE tasks SET lease_until=0 WHERE task_id=?",(self.task,))
        self.db.expire_leases()
        b=self.db.acquire(self.task,"worker-2")
        self.assertEqual(b["token"],2)
        prep={"chunks":[{"row":0},{"row":1}]}
        self.assertTrue(self.db.complete(self.task,2,"worker-2",prep))
        self.assertFalse(self.db.check(self.task,1,"worker-1"))
        self.assertFalse(self.db.complete(self.task,1,"worker-1",{"bad":True}))
        self.assertTrue(self.db.complete(self.task,2,"worker-2",prep))
        self.assertEqual([x["status"] for x in self.db.query("SELECT status FROM attempts ORDER BY fencing_token")],
                         ["REJECTED","ACCEPTED"])
        self.assertEqual(len(self.db.query("SELECT * FROM tasks WHERE stage='PROCESS_CHUNK'")),2)
    def test_barriers_and_finish(self):
        self.db.acquire(self.task,"w")
        self.db.complete(self.task,1,"w",{"chunks":[{"row":0},{"row":1}]})
        tasks=self.db.query("SELECT * FROM tasks WHERE stage='PROCESS_CHUNK' ORDER BY seq")
        for i,t in enumerate(tasks):
            self.db.acquire(t["task_id"],"w")
            self.db.complete(t["task_id"],1,"w",{"key":str(i)})
            if i==0:
                self.assertEqual(self.db.get_job(self.job)["stage"],"PROCESS_CHUNK")
        for stage,result in [("MERGE_REGIONS",{"regions":[[1,2,3,4]],"key":"interior"}),
                             ("CLASSIFY_REGION",{"key":"classified"}),
                             ("ASSEMBLE_IMAGE",{"image":"i","report":"r"})]:
            task=self.db.query("SELECT task_id FROM tasks WHERE stage=?",(stage,))[0]["task_id"]
            self.db.acquire(task,"w")
            self.db.complete(task,1,"w",result)
        self.assertEqual(self.db.get_job(self.job)["status"],"COMPLETED")
    def test_idempotent_image(self):
        self.assertEqual(self.db.image_begin("A","sha","another.png")["status"],"READY")
        with self.assertRaises(ValueError):
            self.db.image_begin("A","different","another.png")
        self.assertEqual(len(self.db.query("SELECT * FROM images")),1)
    def test_failed_job(self):
        self.db.acquire(self.task,"w")
        self.db.complete(self.task,1,"w",error="no quorum")
        self.assertEqual(self.db.get_job(self.job)["status"],"FAILED")

class MemoryPipeline(Pipeline):
    def __init__(self):
        self.store={}
        self.job_id="test"
        self.base="test"
        self.n=0
    def save(self,name,data,kind=""):
        self.n+=1
        key=f"{self.n}/{name}"
        self.store[key]=data
        return key
    def get(self,key):
        return self.store[key]

class AnalysisTests(unittest.TestCase):
    def test_grid(self):
        chunks=grid(641,643,4,4)
        self.assertEqual(len(chunks),16)
        self.assertEqual(sum((c["core"][2]-c["core"][0])*(c["core"][3]-c["core"][1]) for c in chunks),641*643)
        self.assertTrue(all(c["crop"][0]<=c["core"][0] and c["crop"][2]>=c["core"][2] for c in chunks))
    def run_image(self,name,params=None):
        pipe=MemoryPipeline()
        raw=(FIXTURES/f"{name}.png").read_bytes()
        digest=sha(raw)
        with patch("worker.storage_call",return_value=raw):
            prep=pipe.prepare({"image_id":name,"params":params or {"rows":4,"cols":4,"brightness":53,"contrast":52,"noise":0}})
        parts=[pipe.chunk({"prep":prep,"chunk":c}) for c in prep["chunks"]]
        merge=pipe.merge({"prep":prep,"parts":parts})
        classified=[pipe.classify({"prep":prep,"region":r}) for r in merge["regions"]]
        final=pipe.assemble({"prep":prep,"merge":merge,"classified":classified})
        self.assertEqual(digest,sha(raw))
        return pipe.json(final["report"]),merge
    def test_boundary_planet_once(self):
        report,merge=self.run_image("A")
        self.assertTrue(merge["regions"])
        boundary=[o for o in report["objects"] if abs(o["x"]-160)<10 and abs(o["y"]-80)<10]
        self.assertEqual(len(boundary),1,report)
        self.assertEqual(boundary[0]["type"],"Планета")
    def test_uniform_no_objects(self):
        report,merge=self.run_image("E")
        self.assertEqual(report["objects"],[])
        self.assertFalse(merge["regions"])
    def test_contour_without_class_is_discarded(self):
        gray=np.zeros((80,80),np.uint8)
        cv2.rectangle(gray,(20,25),(50,35),80,-1)
        contour=np.array([[20,25],[50,25],[50,35],[20,35]],np.int32).reshape(-1,1,2)
        self.assertIsNone(analyze_contour(gray,contour,{"x":0,"y":0,"path":"test"}, np.zeros_like(gray),gray.shape))
    def assemble_objects(self,objects):
        pipe=MemoryPipeline()
        raw=(FIXTURES/"E.png").read_bytes()
        with patch("worker.storage_call",return_value=raw):
            prep=pipe.prepare({"image_id":"E","params":{"rows":4,"cols":4}})
        interior=pipe.save_json("interior.json",objects)
        final=pipe.assemble({"prep":prep,"merge":{"key":interior},"classified":[]})
        return pipe.json(final["report"])
    def test_individual_stars_are_exported(self):
        star=make_object("Звезда",60,60,2,12,230,"test")
        report=self.assemble_objects([star])
        self.assertEqual(len(report["objects"]),1)
        self.assertEqual(report["counts"],{"Звезда":1})
        self.assertEqual(set(COLORS),{"Комета","Планета","Галактика","Звёздное поле","Туманность","Звезда"})
    def test_star_field_is_exported(self):
        stars=[make_object("Звезда",270+i*10,270+j*10,2,12,230,"test") for i in range(8) for j in range(8)]
        stars.append(make_object("Звезда",30,30,2,12,230,"test"))
        report=self.assemble_objects(stars)
        self.assertEqual(report["counts"],{"Звёздное поле":1,"Звезда":1})
        self.assertEqual(len(report["objects"]),2)
    def test_nebula_through_all_stages(self):
        image=np.zeros((640,640,3),np.uint8)
        cv2.ellipse(image,(310,310),(150,40),25,0,360,(110,110,110),-1)
        image=cv2.GaussianBlur(image,(0,0),14)
        (FIXTURES/"nebula.png").write_bytes(png(image))
        report,_=self.run_image("nebula")
        self.assertEqual(report["counts"].get("Туманность"),1)
    def test_star_through_all_stages(self):
        image=np.zeros((640,640,3),np.uint8)
        cv2.circle(image,(80,80),4,(245,245,245),-1)
        (FIXTURES/"star.png").write_bytes(png(image))
        report,_=self.run_image("star")
        self.assertEqual(report["counts"],{"Звезда":1})
    def test_galaxies_across_chunks(self):
        y,x=np.mgrid[:960,:960]
        gray=np.full((960,960),4.0)
        for cx,cy,a,b,angle in [(240,240,52,24,.4),(690,640,65,28,-.35)]:
            dx,dy=x-cx,y-cy
            u,v=dx*np.cos(angle)+dy*np.sin(angle),-dx*np.sin(angle)+dy*np.cos(angle)
            r=(u/a)**2+(v/b)**2
            gray+=160*np.exp(-r/2)+100*np.exp(-r*1.8)
        image=np.repeat(np.clip(gray,0,255).astype(np.uint8)[:,:,None],3,axis=2)
        (FIXTURES/"galaxies.png").write_bytes(png(image))
        report,_=self.run_image("galaxies",{"rows":4,"cols":4})
        self.assertEqual(report["counts"].get("Галактика"),2,report)
        self.assertEqual(report["counts"].get("Туманность",0),0,report)
        self.assertEqual(report["analysis_version"],ANALYSIS_VERSION)
    def test_closeup_galaxy_spans_frame(self):
        y,x=np.mgrid[:800,:960]
        dx,dy=x-490,y-400
        u,v=dx*.94+dy*.34,-dx*.34+dy*.94
        r=np.sqrt((u/320)**2+(v/185)**2)
        theta=np.arctan2(v/185,u/320)
        gray=4+90*np.exp(-r*r/2)+155*np.exp(-((u/20)**2+(v/16)**2)/2)+20*np.cos(5*theta+7*r)*np.exp(-r*r/2)
        image=np.repeat(np.clip(gray,0,255).astype(np.uint8)[:,:,None],3,axis=2)
        (FIXTURES/"closeup.png").write_bytes(png(image))
        report,_=self.run_image("closeup",{"rows":4,"cols":4})
        galaxies=[o for o in report["objects"] if o["type"]=="Галактика"]
        self.assertEqual(len(galaxies),1,report)
        self.assertGreater(galaxies[0]["radius"],.35*image.shape[1])
        self.assertEqual(report["counts"].get("Туманность",0),0)
        self.assertFalse(any(o["type"]=="Комета" and in_galaxy_halo(o,galaxies[0]) for o in report["objects"]))
    def test_large_uniform_disk_not_galaxy(self):
        image=np.full((640,640),4,np.uint8)
        cv2.ellipse(image,(320,320),(270,200),15,0,360,240,-1)
        self.assertIsNone(detect_large_galaxy(image,1,1))
    def test_ring_galaxy_with_dust_lane(self):
        y,x=np.mgrid[:800,:800]
        dx,dy=x-400,y-390
        u,v=dx*.8+dy*.6,-dx*.6+dy*.8
        r=np.sqrt((u/145)**2+(v/85)**2)
        gray=4+200*np.exp(-((u/45)**2+(v/20)**2)/2)+75*np.exp(-((r-1)/.18)**2/2)+25*np.exp(-r**2/2)
        lane=(((u+12)/45)**2+((v+3)/5)**2)<1
        gray[lane]-=65
        image=np.repeat(np.clip(gray,0,255).astype(np.uint8)[:,:,None],3,axis=2)
        cv2.circle(image,(80,80),4,(245,245,245),-1)
        (FIXTURES/"ring.png").write_bytes(png(image))
        report,_=self.run_image("ring",{"rows":4,"cols":4})
        self.assertEqual(report["counts"].get("Галактика"),1,report)
        self.assertEqual(report["counts"].get("Туманность",0),0,report)
        self.assertEqual(report["counts"].get("Комета",0),0,report)
        self.assertEqual(report["counts"].get("Звезда"),1,report)
    def test_bright_elliptical_disk_not_global_galaxy(self):
        image=np.zeros((640,640),np.uint8)
        cv2.ellipse(image,(300,300),(44,32),15,0,360,240,-1)
        self.assertEqual(detect_galaxies(image,1,1),[])
    def test_dark_gradient_no_false_objects(self):
        rng=np.random.default_rng(42)
        gray=np.clip(3+np.linspace(0,12,1280)[:,None]+rng.normal(0,0.6,(1280,960)),0,255).astype(np.uint8)
        image=np.repeat(gray[:,:,None],3,axis=2)
        (FIXTURES/"dark.png").write_bytes(png(image))
        report,_=self.run_image("dark",{"rows":4,"cols":4})
        self.assertEqual(report["objects"],[])
    def test_long_comet_above_noise(self):
        image=np.full((640,640,3),5,np.uint8)
        cv2.ellipse(image,(300,300),(150,8),0,0,360,(90,90,90),-1)
        cv2.circle(image,(430,300),9,(230,230,230),-1)
        path=FIXTURES/"comet.png"
        path.write_bytes(png(image))
        objects=detect_comet_candidates(path,np.zeros(image.shape[:2],np.uint8))
        self.assertTrue(any(o["type"]=="Комета" and o["radius"]>100 for o in objects),objects)
    def test_symmetric_streak_without_head_not_comet(self):
        image=np.full((640,640,3),5,np.uint8)
        cv2.ellipse(image,(300,300),(150,8),0,0,360,(100,100,100),-1)
        path=FIXTURES/"streak.png"
        path.write_bytes(png(image))
        self.assertEqual(detect_comet_candidates(path,np.zeros(image.shape[:2],np.uint8)),[])
    def test_objects_marked_with_circles(self):
        image=np.zeros((100,100,3),np.uint8)
        objects=[make_object("Планета",50,50,12,100,200,"test"),
                 make_object("Звезда",15,15,2,12,200,"test")]
        draw_objects(image,objects)
        expected=np.zeros_like(image)
        cv2.circle(expected,(50,50),12,(0,255,0),1,cv2.LINE_AA)
        cv2.circle(expected,(15,15),2,(0,255,255),1,cv2.LINE_AA)
        np.testing.assert_array_equal(image,expected)
    def test_params_change_pixels_and_dimensions(self):
        img=np.full((10,20,3),100,np.uint8)
        out=preview(img,{"brightness":60,"contrast":60,"scale":150})
        self.assertEqual(out.shape,(15,30,3))
        self.assertNotEqual(int(out[0,0,0]),100)

class StorageTests(unittest.TestCase):
    def setUp(self):
        self.data=b"immutable image content"
        self.meta={"image_id":"A","sha256":sha(self.data),"key":"A/"+sha(self.data)}
        self.raft=Mock()
        self.raft.barrier.return_value=2
        self.raft.metadata.return_value={}
        self.raft.propose.return_value=7
    def test_write_only_after_two_copies(self):
        def write(i,k,data):
            if i==3:
                raise IOError("offline")
            self.assertEqual(data,self.data)
            return True
        with patch.object(agent,"RAFT",self.raft),patch.object(agent,"write_copy",side_effect=write):
            self.assertEqual(agent.write_image("A",self.data)["index"],7)
            self.raft.propose.assert_called_once()
    def test_no_write_quorum_no_proposal(self):
        def write(i,k,data):
            if i!=1:
                raise IOError("offline")
            return True
        with patch.object(agent,"RAFT",self.raft),patch.object(agent,"write_copy",side_effect=write):
            with self.assertRaises(HTTPException) as e:
                agent.write_image("A",self.data)
            self.assertEqual(e.exception.status_code,503)
            self.raft.propose.assert_not_called()
    def test_write_no_raft_quorum(self):
        self.raft.barrier.return_value=None
        with patch.object(agent,"RAFT",self.raft),patch.object(agent,"write_copy") as w:
            with self.assertRaises(HTTPException):
                agent.write_image("A",self.data)
            w.assert_not_called()
    def test_read_repair_empty_leader(self):
        self.raft.metadata.return_value={"A":self.meta}
        def fetch(i,k):
            if i==1:
                raise IOError("offline")
            return self.data if i==2 else None
        with patch.object(agent,"RAFT",self.raft),patch.object(agent,"ID",3),patch.object(agent,"fetch_copy",side_effect=fetch),patch.object(agent,"write_copy") as w:
            result=agent.download("A")
            self.assertEqual(result.body,self.data)
            w.assert_called_once_with(3,self.meta["key"],self.data)
    def test_read_no_data_quorum(self):
        def fetch(i,k):
            if i!=2:
                raise IOError("offline")
            return self.data
        with patch.object(agent,"fetch_copy",side_effect=fetch):
            with self.assertRaises(HTTPException):
                agent.read_copies(self.meta)
    def test_corrupted_copy_detected(self):
        with patch.object(agent,"fetch_copy",side_effect=lambda i,k:b"corrupt" if i==1 else self.data):
            source,data,replies,valid=agent.read_copies(self.meta)
            self.assertEqual(set(valid),{2,3})
            self.assertEqual(data,self.data)
    def test_duplicate_write_no_duplicate_metadata(self):
        self.raft.metadata.return_value={"A":dict(self.meta,index=2,term=1)}
        with patch.object(agent,"RAFT",self.raft),patch.object(agent,"write_copy") as w:
            self.assertEqual(agent.write_image("A",self.data)["index"],2)
            w.assert_not_called()
            self.raft.propose.assert_not_called()
    def test_corrupt_png(self):
        with self.assertRaises(HTTPException):
            validate((FIXTURES/"D.png").read_bytes())
        validate((FIXTURES/"E.png").read_bytes())

if __name__ == "__main__":
    main()
