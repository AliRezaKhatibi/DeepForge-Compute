"""Public CIFAR/ciFAIR baseline interoperability test, not private research code."""
import base64,csv,gzip,hashlib,io,json,os,platform,time,urllib.request
from pathlib import Path
import numpy as np

REF={10:("21a98d6c7f35171a232041d167d39e5e56c3230f",249),100:("e1acb4df46c847bf6988bf97a8e4f5977ee37d22",621)}
MODELS={"dino":("facebook/dinov2-small","ed25f3a31f01632728cabb09d1542f84ab7b0056"),"clip":("openai/clip-vit-base-patch32","3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")}
SSCD="https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"

def sha(x):return hashlib.sha256(x).hexdigest()
def read_reference(raw,n):
    blob,count=REF[n]
    if hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=blob:raise ValueError("reference hash")
    reader=csv.DictReader(io.StringIO(raw.decode()))
    if reader.fieldnames!=["TestID","TrainID","Distance","Judgment"]:raise ValueError("reference schema")
    pairs={}
    for row in reader:
        q,g,j=map(int,(row["TestID"],row["TrainID"],row["Judgment"]))
        if not(0<=q<10000 and 0<=g<50000 and j in (0,1,2)):raise ValueError("reference range")
        if j<2:pairs.setdefault(q,set()).add(g)
    if len(pairs)!=count:raise ValueError("reference count")
    return {q:sorted(pairs[q]) for q in sorted(pairs)}

def metrics(pairs,ranks):
    targets=[set(v) for v in pairs.values()]
    if len(targets)!=len(ranks):raise ValueError("query alignment")
    result={}
    for k in (1,5,10,50,100):
        hits=[len(t.intersection(map(int,r[:k]))) for t,r in zip(targets,ranks)]
        result[str(k)]={"query_success":sum(v>0 for v in hits)/len(hits),"annotated_pair_recall":sum(hits)/sum(map(len,targets))}
    return {"at_k":result,"mrr_at_100":float(np.mean([next((1/(i+1) for i,v in enumerate(r) if v in t),0.) for t,r in zip(targets,ranks)]))}

def pixel_features(images,method):
    from PIL import Image
    from scipy.fft import dctn
    rows=[]
    for x in images:
        gray=Image.fromarray(x).convert("L")
        if method=="dhash":
            v=np.asarray(gray.resize((9,8),Image.Resampling.LANCZOS));bits=(v[:,1:]>v[:,:-1]).ravel()
        elif method=="phash":
            d=dctn(np.asarray(gray.resize((32,32),Image.Resampling.LANCZOS),dtype=float),norm="ortho")[:8,:8].ravel()
            bits=d>np.median(d[1:]);bits[0]=False
        else:raise ValueError("method")
        rows.append((bits.astype(np.float32)*2-1)/8)
    return np.stack(rows)

def exact_hash_ranks(gallery,queries):
    index={}
    for i,x in enumerate(gallery):index.setdefault(sha(x.tobytes()),[]).append(i)
    ranks=np.array([(index.get(sha(x.tobytes()),[])[:100]+[-1]*100)[:100] for x in queries],dtype=np.int32)
    return ranks,(ranks>=0).astype(np.float32)

def cosine_rank(gallery,queries):
    import torch
    g=torch.as_tensor(gallery,dtype=torch.float32,device="cuda")
    q=torch.as_tensor(queries,dtype=torch.float32,device="cuda")
    if not(torch.isfinite(g).all() and torch.isfinite(q).all()):raise ValueError("nonfinite features")
    ranks=[];scores=[]
    for x in q.split(32):
        score=x@g.T
        ids=torch.argsort(score,descending=True,stable=True,dim=1)[:,:100]
        ranks.extend(ids.cpu().numpy());scores.extend(score.gather(1,ids).cpu().numpy())
    return np.asarray(ranks),np.asarray(scores)

def deep_features(images,method):
    import torch
    from PIL import Image
    from torchvision import transforms
    if method=="sscd":
        file=Path("sscd_disc_mixup.torchscript.pt")
        if not file.exists():urllib.request.urlretrieve(SSCD,file)
        with file.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
        net=torch.jit.load(str(file),map_location="cuda").eval()
        tf=transforms.Compose([transforms.Resize((288,288)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        def forward(xs):return net(torch.stack([tf(x) for x in xs]).cuda())
        prov={"url":SSCD,"sha256":digest,"preprocess":"288 square"}
    else:
        from huggingface_hub import snapshot_download
        from transformers import AutoImageProcessor,AutoModel,CLIPVisionModelWithProjection
        repo,rev=MODELS[method]
        path=Path(snapshot_download(repo,revision=rev,allow_patterns=["*.json","model.safetensors"] if method=="dino" else ["*.json","pytorch_model.bin"]))
        proc=AutoImageProcessor.from_pretrained(path,local_files_only=True)
        if method=="dino":
            net=AutoModel.from_pretrained(path,local_files_only=True,use_safetensors=True).eval().cuda()
            def forward(xs):return net(**proc(images=xs,return_tensors="pt").to("cuda")).last_hidden_state[:,0]
        else:
            net=CLIPVisionModelWithProjection.from_pretrained(path,local_files_only=True,weights_only=True).eval().cuda()
            def forward(xs):return net(**proc(images=xs,return_tensors="pt").to("cuda")).image_embeds
        files={}
        for f in path.iterdir():
            if f.is_file():
                with f.open("rb") as stream:files[f.name]=hashlib.file_digest(stream,"sha256").hexdigest()
        prov={"repository":repo,"revision":rev,"sha256":files}
    out=[]
    with torch.inference_mode():
        for i in range(0,len(images),64):
            z=forward([Image.fromarray(x) for x in images[i:i+64]]).float()
            if z.ndim!=2 or not torch.isfinite(z).all() or (z.norm(dim=1)==0).any():raise ValueError("invalid features")
            out.append(torch.nn.functional.normalize(z,dim=1).cpu().numpy())
    return np.concatenate(out),prov

def run(n,method,nonce,code_sha):
    import torch,torchvision,scipy,PIL
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):raise RuntimeError("T4 required")
    torch.manual_seed(7001);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    started=time.monotonic()
    cls=torchvision.datasets.CIFAR10 if n==10 else torchvision.datasets.CIFAR100
    train=cls("public-data",train=True,download=True);test=cls("public-data",train=False,download=True)
    if len(train)!=50000 or len(test)!=10000:raise ValueError("dataset size")
    ref_url="https://api.github.com/repos/cvjena/cifair/git/blobs/"+REF[n][0]
    with urllib.request.urlopen(urllib.request.Request(ref_url,headers={"User-Agent":"DeepForge-Compute-public-benchmark"}),timeout=60) as response:
        raw=base64.b64decode(json.load(response)["content"])
    pairs=read_reference(raw,n);q=test.data[list(pairs)]
    if method=="sha256":
        ranks,scores=exact_hash_ranks(train.data,q);prov={"method":"RGB uint8 pixel SHA256"}
    elif method in ("phash","dhash"):
        ranks,scores=cosine_rank(pixel_features(train.data,method),pixel_features(q,method));prov={"method":"64-bit normalized Hamming"}
    elif method in MODELS or method=="sscd":
        f,prov=deep_features(np.concatenate([train.data,q]),method)
        ranks,scores=cosine_rank(f[:50000],f[50000:])
    else:raise ValueError("unknown method")
    if ranks.shape!=(len(pairs),100) or scores.shape!=ranks.shape or not np.isfinite(scores).all():raise ValueError("incomplete retrieval")
    for row in ranks:
        valid=row[row>=0]
        if (valid>=50000).any() or len(set(map(int,valid)))!=len(valid):raise ValueError("invalid ranking")
    torch.cuda.synchronize()
    result={"nonce":nonce,"code_sha256":code_sha,"dataset":n,"method":method,"device":torch.cuda.get_device_name(0),"versions":{"python":platform.python_version(),"torch":str(torch.__version__),"torchvision":str(torchvision.__version__),"numpy":np.__version__,"scipy":scipy.__version__,"pillow":PIL.__version__},"gallery_count":len(train),"query_count":len(pairs),"query_ids":list(pairs),"reference_blob":REF[n][0],"train_sha256":sha(train.data.tobytes()),"test_sha256":sha(test.data.tobytes()),"train_labels_sha256":sha(np.asarray(train.targets,dtype="<i8").tobytes()),"test_labels_sha256":sha(np.asarray(test.targets,dtype="<i8").tobytes()),"model":prov,"seconds":time.monotonic()-started,"metrics":metrics(pairs,ranks),"ranks":ranks.tolist(),"scores":scores.tolist()}
    return result

def seal(result,recipient):
    from cryptography.hazmat.primitives import hashes,serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    pub=serialization.load_pem_public_key(recipient.encode())
    key=AESGCM.generate_key(bit_length=256);nonce=os.urandom(12)
    data=gzip.compress(json.dumps(result,allow_nan=False,separators=(",",":")).encode(),mtime=0)
    ciphertext=AESGCM(key).encrypt(nonce,data,b"DFC1")
    wrapped=pub.encrypt(key,padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),algorithm=hashes.SHA256(),label=None))
    return json.dumps({"format":"DFC1","wrapped_key":base64.b64encode(wrapped).decode(),"nonce":base64.b64encode(nonce).decode(),"ciphertext":base64.b64encode(ciphertext).decode()},separators=(",",":")).encode()
