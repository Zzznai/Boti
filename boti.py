"""Boti v2. New 10B-token run. See README.md."""
from pathlib import Path
import argparse, contextlib, hashlib, math, os, random, shutil, time, urllib.request, zipfile
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
V,D,H,L,T,M,KV=65536,1024,16,24,4096,4864,4
TARGET=10_000_000_000
EOT='<|endoftext|>'
CURATED='mdonigian/fineweb-edu-curated'
OFFICIAL='HuggingFaceFW/fineweb-edu'
FILES={'HuggingFaceFW/fineweb-edu': ('main',
                               [('sample/10BT/000_00000.parquet',
                                 2152819114,
                                 'b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871'),
                                ('sample/10BT/001_00000.parquet',
                                 2152222432,
                                 '3fcf2dc69cd52503986276d3d2d26a8c356d0f2ea28a0de4fdbda8cf87755693'),
                                ('sample/10BT/002_00000.parquet',
                                 2151796315,
                                 '547ae182d132c9f06b6ce63149567208ea9f57630bfd9b1a2938e504f0c9ebd7'),
                                ('sample/10BT/003_00000.parquet',
                                 2152437524,
                                 '22184e6eb25759ddd97783751ffc73e1705dfa2542e630dae1f2a8bac8ee6ddb'),
                                ('sample/10BT/004_00000.parquet',
                                 2152338550,
                                 '33557ddd87a07a4ae6fcaf7a4789c7b484e5cc0c273ca12a65b74200e6d8748b'),
                                ('sample/10BT/005_00000.parquet',
                                 2152189947,
                                 'e08d79927ecb377786572cd854817c748ceb8880878b1a0eb91abf8c85d505ea'),
                                ('sample/10BT/006_00000.parquet',
                                 2152689867,
                                 '554fa2613c9261d6c9c396caab881de3160175794c6c3e1856bf28a0e9cb9b76'),
                                ('sample/10BT/007_00000.parquet',
                                 2150686637,
                                 '4b7d1f697d4afff7f5f65cb7aa4d83acc6db716da4d46ea23399d0c50608c6e3'),
                                ('sample/10BT/008_00000.parquet',
                                 2151274846,
                                 'a6d9dcc0c72ecd7c7f0173c2d06b3a4249a2ccaa94961469d1a522ca689bbf1a'),
                                ('sample/10BT/009_00000.parquet',
                                 2151913277,
                                 'f836cd3c70b95776699eb6c356b2dbf702816e25dcf39992f5c80a29029d23c3'),
                                ('sample/10BT/010_00000.parquet',
                                 2152798864,
                                 'e5a2eae25f057f0856a10bfae314c6ca8ea8bb08456d2131e9e89b2b8305e2f6'),
                                ('sample/10BT/011_00000.parquet',
                                 2152323681,
                                 'db71cf0425bb3d1813a09f12ff1acd6dabdfb91a2e4f141960254ee5a7f036e7'),
                                ('sample/10BT/012_00000.parquet',
                                 2152069689,
                                 '08b47a3e1c25161f796d2f8dbf99ccf60affdebdcea4910833d0d5783315551f'),
                                ('sample/10BT/013_00000.parquet',
                                 540632672,
                                 'b393f51fefab26cd6f4c8f65707c1924f6666c4961a0ebebe04bb57f7ec832de')]),
 'mdonigian/fineweb-edu-curated': ('e300861750a006af42cb1d9ec2846368a6e0a4ee',
                                   [('data_0000.parquet',
                                     3301516976,
                                     'c0e3e348e53b5241f314213f075893f2118ab7016bb3c7cc458d3aa16cfa2cf9'),
                                    ('data_0001.parquet',
                                     3639641483,
                                     '967f2374cdd3c8690d7fdcd2d66042a8dba2529556dcf114ecde275450c5bc25'),
                                    ('data_0002.parquet',
                                     3208327799,
                                     '20faa0ec2e70125d7702b75b33926dcd97d351210be41d93317524eb59c980e8'),
                                    ('data_0003.parquet',
                                     1904987742,
                                     '315d5ddb2ffaf2ebcbcaafc8d8ffd9da60a4765c00864731a559da1546dfe6d9')])}


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.RMSNorm(D,eps=1e-5)
        self.qkv=nn.Linear(D,D+2*KV*(D//H),bias=False)
        self.out=nn.Linear(D,D,bias=False)
        self.norm2=nn.RMSNorm(D,eps=1e-5)
        self.up=nn.Linear(D,2*M,bias=False)
        self.down=nn.Linear(M,D,bias=False)
    def forward(self,x,c,s,cache=None,index=0,start=0):
        b,t,_=x.shape
        width=D//H
        q,k,v=self.qkv(self.norm(x)).split((D,KV*width,KV*width),dim=-1)
        q=q.view(b,t,H,width).transpose(1,2)
        k=k.view(b,t,KV,width).transpose(1,2)
        v=v.view(b,t,KV,width).transpose(1,2)
        c,s=c.to(q.dtype),s.to(q.dtype)
        def rotate(y):
            a,z=y.chunk(2,-1)
            return torch.cat((a*c-z*s,z*c+a*s),dim=-1)
        q,k=rotate(q),rotate(k)
        if cache is not None:
            if cache[index] is None:
                cache[index]=k.new_empty(2,b,KV,T,width)
            keys,values=cache[index].unbind()
            keys[:,:,start:start+t].copy_(k)
            values[:,:,start:start+t].copy_(v)
            k,v=keys[:,:,:start+t],values[:,:,:start+t]
        # A single new query may see the entire prefix. For chunks, offset the mask.
        mask=None
        if start and t>1:
            mask=torch.ones((t,start+t),device=x.device,dtype=torch.bool).tril(start)
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,
                    is_causal=(start==0),enable_gqa=True)
        x=x+self.out(y.transpose(1,2).reshape(b,t,D))
        gate,value=self.up(self.norm2(x)).chunk(2,-1)
        return x+self.down(F.silu(gate)*value)
class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(V,D)
        self.blocks=nn.ModuleList(Block() for _ in range(L))
        self.norm=nn.RMSNorm(D,eps=1e-5)
        phase=torch.outer(torch.arange(T).float(),10000**(-torch.arange(0,D//H,2).float()/(D//H)))
        self.register_buffer('cos',phase.cos(),persistent=False)
        self.register_buffer('sin',phase.sin(),persistent=False)
        for p in self.parameters():
            if p.ndim>1: nn.init.normal_(p,std=.02)
        for b in self.blocks:
            for layer in (b.out,b.down): nn.init.normal_(layer.weight,std=.02/math.sqrt(2*L))

    def forward(self,x,last=False,cache=None,start=0):
        t=x.size(1)
        if start<0 or t<1 or start+t>T or (start and cache is None):
            raise ValueError('Invalid context length or cache offset')
        if cache is not None and (self.training or torch.is_grad_enabled()):
            raise ValueError('Cache requires eval mode and inference_mode')
        x=self.emb(x)
        c,s=self.cos[start:start+t],self.sin[start:start+t]
        for i,b in enumerate(self.blocks):x=b(x,c,s,cache,i,start)
        return F.linear(self.norm(x[:,-1:] if last else x),self.emb.weight)

class Decoder:
    """One sequence per instance. Rebuild on overflow to preserve v1 sliding semantics."""
    def __init__(self,net):
        self.net=net
        self.dev=next(net.parameters()).device
        self.cache=[None]*L
        self.count=0

    @torch.inference_mode()
    def next(self,ids):
        if self.count and len(ids)!=self.count+1:
            raise ValueError('Append one token at a time')
        start=self.count if self.count<T else 0
        new=ids[-1:] if start else ids[-T:]
        x=torch.tensor([new],device=self.dev)
        z=self.net(x,last=True,cache=self.cache,start=start)
        self.count=len(ids)
        return z[0,0].float()

def fetch(out,source,i):
    rev,files=FILES[source]
    name,size,expected=files[i]
    path=out/Path(name).name
    if path.exists() and path.stat().st_size==size:
        with path.open('rb') as f:
            if digest(f)==expected: return path
    url=f'https://huggingface.co/datasets/{source}/resolve/{rev}/{name}'
    tmp=path.with_suffix('.partial')
    print(f'Downloading {name} ({size/1e9:.2f} GB)',flush=True)
    for attempt in range(3):
        try:
            h=hashlib.sha256()
            with urllib.request.urlopen(url,timeout=240) as r,tmp.open('wb') as f:
                for block in iter(lambda:r.read(4*1024**2),b''):
                    h.update(block)
                    f.write(block)
                    if f.tell()%(256*1024**2)==0: print(f.tell()//2**20,'MiB',flush=True)
            if h.hexdigest()!=expected: raise ValueError('File checksum mismatch')
            tmp.replace(path)
            return path
        except (OSError,ValueError):
            if attempt==2: raise
            time.sleep(3)

def digest(f):
    h=hashlib.sha256()
    for block in iter(lambda:f.read(4*1024**2),b''): h.update(block)
    return h.hexdigest()

def save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)

# Seeded row group order. A checkpoint records the group, chunk and token offset.
def chunks(path,file_id,start=0,skip=0):
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as p:
        groups=list(range(p.num_row_groups))
        random.Random(111+file_id).shuffle(groups)
        for g in range(start,len(groups)):
            for j,b in enumerate(p.iter_batches(batch_size=512,row_groups=[groups[g]],columns=['text'])):
                if g==start and j<skip: continue
                docs=[v for v in b.column(0).to_pylist() if v and v.strip()]
                random.Random(f'11-{file_id}-{g}-{j}').shuffle(docs)
                yield g,j,docs

def setup(out,path):
    import itertools
    from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders
    # Reserve the first 1% of each shuffled chunk from training and tokenizer fitting.
    def sample():
        for _,_,docs in itertools.islice(chunks(path,0),32):
            yield docs[max(1,len(docs)//100):]
    print('Training English BPE on training documents...',flush=True)
    tok=Tokenizer(models.BPE())
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    tok.train_from_iterator(sample(),trainers.BpeTrainer(vocab_size=V,special_tokens=[EOT],
                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False))
    assert tok.get_vocab_size()==V and tok.token_to_id(EOT)==0
    valid=[0]
    for _,_,docs in chunks(path,0):
        for e in tok.encode_batch(docs[:max(1,len(docs)//100)]):
            valid.extend(e.ids);valid.append(0)
        if len(valid)>=128*T+1: break
    if len(valid)<T+1: raise ValueError('Too little validation text')
    n=min(128,(len(valid)-1)//T)
    save(torch.tensor(valid[:n*T+1]),out/'valid.pt')
    tok.save(str(out/'tokenizer.json'))
    return tok

@torch.inference_mode()
def generate(model,tok,prompt,a):
    model.eval()
    ids=[0]+tok.encode(prompt).ids
    result=[]
    dev=next(model.parameters()).device
    decoder=Decoder(model)
    for _ in range(a.tokens):
        logits=decoder.next(ids)
        if result:
            recent=list(set(result[-64:]))
            v=logits[recent]
            logits[recent]=torch.where(v>0,v/1.1,v*1.1)
        if a.temperature==0: i=int(logits.argmax())
        else:
            prob,idx=(logits/a.temperature).softmax(-1).sort(descending=True)
            prob[prob.cumsum(0)-prob>.92]=0
            i=int(idx[torch.multinomial(prob,1)])
        if not i: break
        ids.append(i);result.append(i)
        if a.chat and tok.decode(result).endswith('\nUser:'): break
    return tok.decode(result).removesuffix('\nUser:').strip()


SOURCES=[(name,i) for name in (OFFICIAL,CURATED) for i in range(len(FILES[name][1]))]
def packed(out,tok,cursor,n):
    """Emit complete batches across document chunks. Cursor points at last label,
    reused as next input. Each independent chunk starts with an EOT sentinel."""
    import array
    i,g0,j0,pos=cursor
    pending=array.array('i')
    for f in range(i,len(SOURCES)):
        name,k=SOURCES[f]
        path=fetch(out,name,k)
        print('Reading',name,path.name,flush=True)
        for g,j,docs in chunks(path,f,g0,j0):
            ids=array.array('i',[0])
            for e in tok.encode_batch(docs[max(1,len(docs)//100):]):
                ids.extend(e.ids); ids.append(0)
            if pos>=len(ids):raise RuntimeError('Invalid data cursor')
            # First zero is shared with the last EOT of the previous chunk.
            offset=pos if not pending else 1
            while offset<len(ids):
                end=min(len(ids),offset+n+1-len(pending))
                pending.extend(ids[offset:end])
                if len(pending)==n+1:
                    yield pending,(f,g,j,end-1)
                    pending=pending[-1:]
                offset=end
            pos=0
        path.unlink()
        g0=j0=pos=0

def stream(out,tok,cursor,n):
    for ids,point in packed(out,tok,cursor,n):
        yield torch.frombuffer(ids,dtype=torch.int32).long(),point

def rate(total):
    warm=TARGET*.02
    frac=min(1.,max(0.,(total-warm)/(TARGET-warm)))
    return .0003*min(1.,total/warm)*(.55+.45*math.cos(math.pi*frac))

def main():
    from tokenizers import Tokenizer
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['benchmark','trial','train','backup','generate'])
    parser.add_argument('--micro',type=int,choices=[1,2,4,8,16],default=1)
    parser.add_argument('--prompt',default='The Earth revolves around the')
    parser.add_argument('--temperature',type=float,default=.6)
    parser.add_argument('--tokens',type=int,default=80)
    parser.add_argument('--until',type=int,help='Cumulative token limit, rounded up to a batch')
    parser.add_argument('--minutes',type=float,help='Soft time limit checked after each training step')
    a=parser.parse_args()
    if a.until is not None and (a.mode!='train' or not 1<=a.until<=TARGET):
        parser.error('Use --until with train and a cumulative target of 1 through 10000000000')
    if a.minutes is not None and (a.mode not in ('trial','train') or not 0<a.minutes<float('inf')):
        parser.error('Use --minutes with trial or train and a positive finite duration')
    started=time.monotonic()
    a.chat=False
    out=ROOT/'base'
    state=out/'resume.pt'
    if a.mode=='backup':
        files=[state]+[out/n for n in ('tokenizer.json','valid.pt','base.pt','results.csv','source.txt')]
        if not all(p.is_file() for p in files):parser.error('No complete checkpoint yet')
        dest=ROOT/'Boti_v2_fresh_resume.zip'
        with zipfile.ZipFile(dest.with_suffix('.partial'),'w',allowZip64=True) as z:
            for p in files+list(ROOT.glob('*.py'))+[ROOT/'README.md']+[ROOT/'requirements.txt']+list(ROOT.glob('my_qa.csv')):
                z.write(p,'Boti_v2_fresh/'+str(p.relative_to(ROOT)))
        dest.with_suffix('.partial').replace(dest)
        print('Download',dest)
        return
    cuda=torch.cuda.is_available()
    if not cuda and a.mode!='generate':parser.error('Use a CUDA-enabled PyTorch GPU Pod')
    if cuda and not torch.cuda.is_bf16_supported(): parser.error('BF16 GPU required')
    dev='cuda' if cuda else 'cpu'
    torch.manual_seed(161)
    model=GPT().to(dev)
    print(torch.cuda.get_device_name(0) if cuda else dev, sum(p.numel() for p in model.parameters()),'parameters',flush=True)
    if a.mode=='generate':
        tok=Tokenizer.from_file(str(out/'tokenizer.json'))
        model.load_state_dict(torch.load(out/'base.pt',weights_only=True,map_location='cpu'))
        if cuda:
            model.emb.bfloat16();model.blocks.bfloat16();model.norm.bfloat16()
        print(a.prompt+generate(model,tok,a.prompt,a))
        return
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,betas=(.9,.95),weight_decay=.1,fused=cuda)
    micro=a.micro*T
    batch=16*T
    def loss(q):
        x=q[:-1].reshape(-1,T).clamp_min(0)
        with torch.autocast(device_type=dev,dtype=torch.bfloat16,enabled=cuda):
            return F.cross_entropy(model(x).flatten(0,1),q[1:])
    def update(seq,total):
        model.train()
        n=len(seq)-1
        opt.param_groups[0]['lr']=rate(total+n)
        opt.zero_grad(set_to_none=True)
        seq=seq.to(dev)
        val=0.
        for start in range(0,n,micro):
            q=seq[start:start+micro+1]
            v=loss(F.pad(q,(0,(1-len(q))%T),value=-100))*((len(q)-1)/n)
            v.backward()
            val=val+v.detach()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        return val
    if a.mode=='benchmark':
        seq=torch.randint(V,(batch+1,),device=dev)
        for i in range(3):update(seq,i*batch)
        torch.cuda.synchronize()
        then=time.monotonic()
        for i in range(10):v=update(seq,(i+3)*batch)
        torch.cuda.synchronize()
        speed=10*batch/(time.monotonic()-then)
        print(f'Synthetic {speed:,.0f} tokens/s | peak allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB | compute only {TARGET/speed/3600:.2f} h | loss {v.item():.4f}')
        return
    out.mkdir(exist_ok=True)
    if shutil.disk_usage(out).free<22*10**9:parser.error('Keep 22 GB free for data and checkpoint writes')
    config=('packed-v2',V,D,H,L,T,M,KV,TARGET,batch)
    if state.exists():
        ck=torch.load(state,map_location='cpu',weights_only=True)
        if ck['config']!=config:raise ValueError('Different model configuration')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        step,total,best,cursor=ck['progress']
        torch.cuda.set_rng_state(ck['rng'])
        del ck
        tok=Tokenizer.from_file(str(out/'tokenizer.json'))
        print('Resuming',step,total,cursor,flush=True)
    else:
        if (out/'base.pt').exists():parser.error('Restore resume.pt before training')
        step,total,best,cursor=0,0,float('inf'),(0,0,0,0)
        tok=setup(out,fetch(out,OFFICIAL,0))
        (out/'results.csv').write_text('step,tokens,validation_loss\n')
        (out/'source.txt').write_text('FineWeb-Edu sample/10BT, HuggingFaceFW; curated fallback mdonigian/fineweb-edu-curated. ODC-By. See README.md.')
    goal=min(TARGET,10_000_000) if a.mode=='trial' else (a.until or TARGET)
    if total>=goal:
        print('Target already reached',total)
        return
    valid=torch.load(out/'valid.pt',weights_only=True).to(dev)
    @torch.no_grad()
    def evaluate():
        model.eval()
        return sum(loss(valid[i:i+micro+1])*min(micro,len(valid)-1-i)
                   for i in range(0,len(valid)-1,micro)).item()/(len(valid)-1)
    initial=total
    then=time.monotonic()
    stop=ROOT/'STOP'
    print('Create an empty STOP file beside boti.py for a safe stop.',flush=True)
    for seq,cursor in stream(out,tok,cursor,batch):
        v=update(seq,total)
        total+=len(seq)-1
        step+=1
        done=total>=goal or stop.exists() or (a.minutes is not None and time.monotonic()-started>=60*a.minutes)
        if step==1 or step%50==0 or done:
            val=v.item()
            speed=(total-initial)/(time.monotonic()-then)
            print(f'{step} | {total:,} tokens | loss {val:.4f} | {speed:,.0f} tokens/s | remaining to {goal:,} ~{max(0,goal-total)/speed/3600:.2f} h',flush=True)
        if step==1 or step%1000==0 or done:
            score=evaluate()
            if not math.isfinite(score):raise ValueError('Invalid validation loss')
            if score<best:
                best=score
                save(model.state_dict(),out/'base.pt')
            with (out/'results.csv').open('a') as log:print(step,total,score,sep=',',file=log)
            print(f'Validation {score:.4f} best {best:.4f}',flush=True)
        if step==1 or step%1000==0 or done:
            save(dict(config=config,model=model.state_dict(),opt=opt.state_dict(),
                      progress=(step,total,best,cursor),rng=torch.cuda.get_rng_state()),state)
            print('Saved resume',step,flush=True)
        if done:
            stop.unlink(missing_ok=True)
            print('Stopped safely at',total,'tokens. Run python boti.py backup before deleting Pod.')
            return
    raise RuntimeError(f'Exhausted available data at {total} tokens. Target was {goal}.')
if __name__=='__main__':main()
