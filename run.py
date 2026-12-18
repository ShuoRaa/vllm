import sys,json,urllib.request as u,time,pathlib,hashlib,shlex

from vllm.entrypoints.cli.main import main
from transformers import AutoTokenizer
host="http://127.0.0.1:8000"
tok=AutoTokenizer.from_pretrained('/model',trust_remote_code=True)
words='the quick brown fox jumps over lazy dogs'.split()
tags=list('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef')
def metrics():
 return {line.split('{')[0]:int(float(line.split()[-1])) for line in u.urlopen(host+'/metrics').read().decode().splitlines() if line.startswith(('vllm:prefix_cache_hits_total{','vllm:prefix_cache_queries_total{'))}
def bench(n,c,suffix):
 shared=''.join(' '+words[i%8] for i in range(n))
 key=f'n{n}-c{c}-s{suffix}'
 for k in range(2):
  with open(f'/out/{key}-{k}.jsonl','w') as f:
   for j in range(c):
    prompt=shared+(' '+tags[j+16*k])*suffix
    ids=tok.encode(prompt)
    assert len(ids)==n+suffix,(key,j,k,len(ids))
    if not k and not j:first=ids
    else:assert ids[:n]==first[:n] and ids[n]!=first[n]
    print(json.dumps(dict(prompt=prompt)),file=f)
 for r in range(1,4):
  stamp=pathlib.Path(f'/out/{key}-{r}.ok')
  if stamp.exists():continue
  u.urlopen(u.Request(host+'/reset_prefix_cache',method='POST')).read()
  results=[]
  for stage,k in zip('ABR',[0,1,0]):
   path=f'/out/{key}-{k}.jsonl'
   name=f'{key}-{r}{stage}.json'
   sys.argv=f'vllm bench serve --model qwen4 --tokenizer /model --backend openai --endpoint /v1/completions --host 127.0.0.1 --port 8000 --dataset-name custom --dataset-path {path} --disable-shuffle --skip-chat-template --custom-output-len 1 --num-prompts {c} --num-warmups 0 --ready-check-timeout-sec 0 --max-concurrency {c} --request-rate inf --temperature 0 --seed 42 --disable-tqdm --percentile-metrics ttft,tpot,itl --metric-percentiles 50,99 --save-result --save-detailed --result-dir /out --result-filename {name}'.split()
   print('START',name,shlex.join(sys.argv),flush=True)
   before=metrics()
   main()
   d=json.load(open('/out/'+name))
   after=metrics()
   delta={k:v-before.get(k,0) for k,v in after.items()}
   print('RESULT',name,d['completed'],d['total_input_tokens'],d['median_ttft_ms'],delta,flush=True)
   assert d['completed']==c and d['total_input_tokens']==c*(n+suffix) and d['total_output_tokens']==c
   results.append([name,hashlib.sha256(open(path,'rb').read()).hexdigest(),delta])
  stamp.write_text(json.dumps(results))
for n in [32768,33856,65536,66496,131072,131776]:bench(n,1,192)
for n,c in [(2500,1),(2500,16),(4096,1),(20480,1),(32640,1),(65408,1),(118336,1),(130944,1)]:bench(n,c,128)
bench(33856,16,192)
pathlib.Path('/out/complete').touch()
