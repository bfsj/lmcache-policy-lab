"""Turn the MIT-licensed public Inferact conversations into reproducible prefix lengths.
Text is data only. Never run contents. Token IDs stay under ignored data/.
"""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import struct
import urllib.request

BASE=Path(__file__).resolve().parent
URL="https://huggingface.co/datasets/Inferact/codex_swebenchpro_traces/resolve/0d52ae8c75738117be9e58c7071bd9a5b43ff78f/codex_swebenchpro.json"
SHA="670f1ae8325fd70aac6ae6bdf4b03bbbd740d6ac8f2b49d8a02daaee3193fbc3"
TOKENIZER_SHA="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
BLOCK=512
MAX_PROMPT=24560
MAX_TURNS=8


def fetch(path):
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        data=urllib.request.urlopen(URL,timeout=180).read()
        if sha256(data).hexdigest()!=SHA:
            raise ValueError("Unexpected public corpus digest")
        path.write_bytes(data)
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=SHA:
        raise ValueError("Wrong or incomplete source")
    return json.loads(raw)


def order(ids):
    return sorted(ids,key=lambda k:sha256(f"agent-quota-v1/{k}".encode()).digest())


def history(turns,tok):
    assert len(turns)%2==0
    ids=[]
    ends=[]
    for i in range(0,min(len(turns),2*MAX_TURNS),2):
        usr,resp=turns[i:i+2]
        assert usr["from"]=="human" and resp["from"]=="gpt"
        question="<|im_start|>user\n"+usr["value"]+"<|im_end|>\n<|im_start|>assistant\n"
        a=tok.encode(question,add_special_tokens=False).ids
        if len(ids)+len(a)>MAX_PROMPT:
            break
        ids.extend(a)
        ends.append(len(ids))
        if len(ends)==MAX_TURNS:
            break
        ids.extend(tok.encode(resp["value"]+"<|im_end|>\n",add_special_tokens=False).ids)
    return ids[:ends[-1]] if ends else [],ends


def keys(ids):
    h=sha256()
    result=[]
    for i in range(0,len(ids)-BLOCK+1,BLOCK):
        h.update(struct.pack("<512I",*ids[i:i+BLOCK]))
        result.append(h.hexdigest()[:32])
    return result


def encode(source,tok_path,dest,manifest):
    import tokenizers
    assert sha256(tok_path.read_bytes()).hexdigest()==TOKENIZER_SHA
    tok=tokenizers.Tokenizer.from_file(str(tok_path))
    sessions=fetch(source)
    assert len(sessions)==610
    rows=[]
    dest.mkdir(exist_ok=True,parents=True)
    for s,g in enumerate(sessions):
        ids,ends=history(g["conversations"],tok)
        blob=struct.pack(f"<{len(ids)}I",*ids)
        assert not ids or max(ids)<151936
        rows.append(dict(sid=s,ends=ends,keys=keys(ids),sha256=sha256(blob).hexdigest()))
        path=dest/f"{s}.u32"
        if path.exists():
            assert path.read_bytes()==blob
        else:
            path.write_bytes(blob)
    meta=dict(url=URL,sha256=SHA,tokenizer_sha=TOKENIZER_SHA,tokenizers=tokenizers.__version__,
              block=BLOCK,max_prompt=MAX_PROMPT,max_turns=MAX_TURNS,sessions=rows)
    out=gzip.compress(json.dumps(meta,separators=(",",":")).encode(),mtime=0)
    manifest.parent.mkdir(exist_ok=True,parents=True)
    if manifest.is_file():
        old=json.loads(gzip.decompress(manifest.read_bytes()))
        assert old["sessions"]==rows
    else:
        manifest.write_bytes(out)
    print(len(rows),sum(bool(r["ends"]) for r in rows),sum(len(r["ends"]) for r in rows))


def metadata(manifest):
    obj=json.loads(gzip.decompress(manifest.read_bytes()))
    assert obj["sha256"]==SHA and obj["tokenizer_sha"]==TOKENIZER_SHA
    assert [obj[k] for k in ("block","max_prompt","max_turns")]==[BLOCK,MAX_PROMPT,MAX_TURNS]
    records=obj["sessions"]
    assert [r["sid"] for r in records]==list(range(610))
    for r in records:
        assert len(r["ends"])<=MAX_TURNS
        assert all(0<x<=MAX_PROMPT for x in r["ends"]) and r["ends"]==sorted(set(r["ends"]))
        assert len(r["keys"])==(r["ends"] or [0])[-1]//BLOCK
    return records


def load_ids(folder,r):
    blob=(folder/(str(r["sid"])+".u32")).read_bytes()
    assert sha256(blob).hexdigest()==r["sha256"]
    ids=list(struct.unpack(f"<{len(blob)//4}I",blob))
    assert keys(ids)==r["keys"] and len(ids)==(r["ends"] or [0])[-1]
    return ids


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=BASE/"data/codex_swebenchpro.json")
    p.add_argument("--tokenizer",type=Path,default=BASE.parent/"models/Qwen3-4B/tokenizer.json")
    p.add_argument("--dest",type=Path,default=BASE/"data/agent-prefix")
    p.add_argument("--manifest",type=Path,default=BASE/"results/session-prefix/corpus.json.gz")
    a=p.parse_args()
    encode(a.source,a.tokenizer,a.dest,a.manifest)
