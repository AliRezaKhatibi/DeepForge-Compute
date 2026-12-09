"""One free-tier public benchmark per invocation; fixed reviewed sources, no private repository access."""
import argparse,base64,hashlib,json,time,uuid
from pathlib import Path
from providers import GOOGLE,SPEC,MCP,ProviderError,colab_probe,colab_token,request
def output(res,prefix):
    if res.get("executionError") or res.get("execution_error") or res.get("outputTruncated") or res.get("output_truncated"):
        raise ProviderError("Remote execution error or truncation")
    rows=[s[len(prefix):] for s in res.get("stdout","").splitlines() if s.startswith(prefix)]
    if len(rows)!=1:raise ProviderError("Missing unique evidence marker")
    return rows[0]

def main(dataset,method):
    token=colab_token();headers,tier,eligible=colab_probe(token)
    if tier!="SUBSCRIPTION_TIER_FREE" or not eligible:raise ProviderError("Free T4 not eligible")
    info=request("GET","https://oauth2.googleapis.com/tokeninfo",params={"access_token":token})
    if "https://www.googleapis.com/auth/colaboratory" not in info.get("scope","").split() or int(info.get("expires_in",0))<1500:raise ProviderError("Token scope/lifetime insufficient")
    m=MCP(headers);m.initialize()
    if not {"create_runtime","execute_code"}<={t.get("name") for t in m.rpc("tools/list",{}).get("tools",[])}:raise ProviderError("Execution capabilities missing")
    rid="deepforge-public-"+uuid.uuid4().hex;name="runtimes/"+rid;session=name+"/sessions/public-benchmark"
    def execute(code,timeout=240):
        return m.tool("execute_code",{"session":session,"executionId":str(uuid.uuid4()),"code":code},timeout=timeout)
    source=Path(__file__).with_name("public_cifar.py").read_text();digest=hashlib.sha256(source.encode()).hexdigest()
    pub=(Path(__file__).resolve().parent.parent/"configs"/"benchmark-recipient.pem").read_text()
    nonce=uuid.uuid4().hex
    try:
        runtime=m.tool("create_runtime",{"runtimeId":rid,"requestId":str(uuid.uuid4()),"runtime":{"runtimeSpec":SPEC}},timeout=240)
        if runtime.get("name")!=name or runtime.get("runtimeSpec")!=SPEC:raise ProviderError("Runtime identity mismatch")
        print("PASS: allocated requested free T4",flush=True)
        setup="import importlib.util,subprocess,sys\nmissing=[p for p in ['cryptography','scipy','torchvision','PIL','numpy'] if importlib.util.find_spec(p) is None]\nassert not missing, 'required package missing'\n"+("assert importlib.util.find_spec('transformers') and importlib.util.find_spec('huggingface_hub'), 'model dependencies missing'\n" if method in ("dino","clip") else "")+"print('DF_READY:1')"
        if output(execute(setup),"DF_READY:")!="1":raise ProviderError("Runtime dependencies")
        code="import contextlib,io\nns={'__name__':'public_cifar'}\nwith contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):\n    exec(compile("+repr(source)+",'public_cifar.py','exec'),ns)\n    result=ns['run']("+repr(dataset)+","+repr(method)+","+repr(nonce)+","+repr(digest)+")\n    sealed=ns['seal'](result,"+repr(pub)+")\nprint('DF_META:'+ns['json'].dumps({'nonce':result['nonce'],'dataset':result['dataset'],'method':result['method'],'gpu':result['device'],'gallery':result['gallery_count'],'queries':result['query_count'],'bytes':len(sealed),'sha256':ns['sha'](sealed)}))"
        meta=json.loads(output(execute(code,timeout=900),"DF_META:"))
        if meta.get("nonce")!=nonce or meta.get("dataset")!=dataset or meta.get("method")!=method or "T4" not in meta.get("gpu","") or meta.get("gallery")!=50000 or meta.get("queries")!={10:249,100:621}[dataset] or not 0<meta.get("bytes",0)<=10000000:raise ProviderError("Evidence identity mismatch")
        parts=[]
        for start in range(0,meta["bytes"],12000):
            part=base64.b64decode(output(execute("import base64\nprint('DF_CHUNK:'+base64.b64encode(sealed["+str(start)+":"+str(start+12000)+"]).decode())"),"DF_CHUNK:"),validate=True)
            if len(part)!=min(12000,meta["bytes"]-start):raise ProviderError("Ciphertext chunk length")
            parts.append(part)
        data=b"".join(parts)
        if hashlib.sha256(data).hexdigest()!=meta["sha256"]:raise ProviderError("Ciphertext integrity")
        obj=json.loads(data)
        if obj.get("format")!="DFC1" or not {"wrapped_key","nonce","ciphertext"}<=obj.keys():raise ProviderError("Invalid envelope")
        p=Path("results/encrypted");p.mkdir(parents=True,exist_ok=True)
        (p/f"cifar{dataset}-{method}.json.gz.dfc").write_bytes(data)
        (p/"transport.json").write_text(json.dumps({k:meta[k] for k in ("dataset","method","gpu","gallery","queries","bytes","sha256")},indent=2))
        print("PASS: complete encrypted public benchmark evidence received; metrics not disclosed",flush=True)
    finally:
        request("DELETE",GOOGLE+"/v1beta/"+name,headers=headers,params={"allowMissing":"true"})
        print("PASS: runtime release request",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dataset",type=int,choices=[10,100],required=True);p.add_argument("--method",choices=["sha256","phash","dhash","sscd","dino","clip"],required=True);a=p.parse_args()
    try:main(a.dataset,a.method)
    except ProviderError as e:raise SystemExit("Public benchmark failed: "+str(e)) from None
    except Exception:raise SystemExit("Public benchmark failed; provider details withheld") from None
