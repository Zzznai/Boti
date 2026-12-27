from pathlib import Path
import argparse, json, os
import torch
from tokenizers import Tokenizer
import boti

HERE = Path(__file__).resolve().parent

class Chat:
    def __init__(self, model, tokenizer, device='auto', turns=4, budget=512, max_new=80):
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
        if self.device == 'cpu': torch.set_num_threads(min(8, os.cpu_count() or 1))
        self.tok = Tokenizer.from_file(str(tokenizer))
        checkpoint = torch.load(model, map_location='cpu', weights_only=True)
        state = checkpoint.get('model', checkpoint)
        self.net = boti.GPT(); self.net.load_state_dict(state, strict=True)
        del checkpoint, state
        self.net = self.net.eval().to(self.device)
        self.turns, self.budget, self.max_new = turns, budget, max_new
        if not (1 <= turns <= 12 and 32 <= max_new < budget <= boti.T-max_new): raise ValueError('Invalid context settings')
        self.history = []

    def prompt(self, q):
        current = 'User: ' + q + '\nAssistant:'
        if len(self.tok.encode(current).ids)+1 > self.budget: raise ValueError('Question is too long; please shorten it.')
        recent = self.history[-self.turns:]
        while True:
            text = ''.join('User: '+u+'\nAssistant: '+a+'\n' for u,a in recent)+current
            ids = [0]+self.tok.encode(text).ids
            if len(ids) <= self.budget: return ids, len(recent)
            recent = recent[1:]

    @torch.inference_mode()
    def answer(self, q, remember=True):
        ids, used = self.prompt(q)
        decoder = boti.Decoder(self.net); generated = []
        for _ in range(self.max_new):
            token = int(decoder.next(ids).argmax().item())
            if token == 0: break
            generated.append(token); ids.append(token)
            text = self.tok.decode(generated).strip()
            if '\nUser:' in text or '\nAssistant:' in text: break
        text = self.tok.decode(generated).strip().split('\nUser:')[0].split('\nAssistant:')[0].strip()
        if remember:
            self.history.append((q,text)); self.history = self.history[-self.turns:]
        return text

    def reset(self): self.history.clear()

def main():
    p=argparse.ArgumentParser(description='Boti compact offline chat')
    p.add_argument('--model',type=Path,default=HERE/'model.pt'); p.add_argument('--tokenizer',type=Path,default=HERE/'tokenizer.json')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); p.add_argument('--turns',type=int,default=4)
    p.add_argument('--budget',type=int,default=512); p.add_argument('--max-new',type=int,default=80); p.add_argument('--self-test',action='store_true')
    a=p.parse_args(); c=Chat(a.model,a.tokenizer,a.device,a.turns,a.budget,a.max_new)
    print(f'Boti | {c.device} | up to {c.turns} paired turns, {c.budget} prompt tokens | /reset, /context, /exit',flush=True)
    if a.self_test:
        for q in ['What is your name?','Who are you?','Are you ChatGPT?','Who created you?','What kind of AI are you?']:
            c.reset(); print(q, '=>', repr(c.answer(q)),flush=True)
        c.reset()
        for q in ['My pet fox is called Zimra.','What is my fox called?','Its favorite color is orange.','What color did I just say?']:
            print('Context',len(c.prompt(q)[0]),'tokens',c.prompt(q)[1],'previous turns:',q,'=>',repr(c.answer(q)),flush=True)
        c.reset(); c.history=[(f'Older turn {i}', 'text '*120) for i in range(10)]; ids,n=c.prompt('What is 2 + 2?'); assert len(ids)<=c.budget and n<=c.turns
        print('Context bound verified:',len(ids),'tokens',n,'prior turns',flush=True); c.reset(); assert not c.history
        return
    while True:
        try: q=input('You > ').strip()
        except (EOFError,KeyboardInterrupt): break
        if not q: continue
        if q=='/exit': break
        if q=='/reset': c.reset(); print('Context cleared.'); continue
        if q=='/context': print(f'{len(c.history)} recent turns kept in memory; {c.budget} prompt-token cap.'); continue
        try: print('Boti >', c.answer(q),flush=True)
        except ValueError as e: print(e)

if __name__=='__main__': main()
