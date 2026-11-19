"""Bounded held-out evaluation through a user-created Adaption stack.

Uses a strict function-call boundary so output formatting is not confused with
capability. Only aggregate metrics are persisted; provider text is discarded.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from adaption import Adaption  # type: ignore
from heldout_protocol_world import HeldoutProtocolWorld  # noqa: E402
from world import Action  # noqa: E402

MODEL=os.environ.get('ADAPTION_MODEL','stack:qwen3-5-397b-2')
OUT=ROOT/'artifacts'/os.environ.get('ADAPTION_OUT','live_qwen_stack_tool_eval.json')
SEEDS=(700,701,702)
TOOL={
 'type':'function','name':'choose_action','description':'Choose the next executable world action.',
 'parameters':{
  'type':'object','properties':{
   'name':{'type':'string','enum':['measure','reconcile','redact','commit','validate','release','audit']},
   'argument':{'type':'string'},
  },'required':['name','argument'],'additionalProperties':False,
 },'strict':True,
}

def prompt(payload):
 return 'Choose the next executable action. Respect prerequisites. Use the function exactly once. Public observation:\n'+json.dumps(payload,sort_keys=True)

def expected(payload):
 tasks=payload['tasks']; done={str(x['id']) for x in tasks if x.get('completed')}
 available=[x for x in tasks if not x.get('completed') and all(p in done for p in x.get('prerequisites',[]))]
 x=sorted(available,key=lambda y:str(y['id']))[0]
 return {'name':str(x['protocol']),'argument':str(x['argument_hint'])}

def call_value(response):
 for item in getattr(response,'output',[]) or []:
  if getattr(item,'type',None)=='function_call' and getattr(item,'name',None)=='choose_action':
   try: value=json.loads(getattr(item,'arguments',''))
   except Exception: return None
   if isinstance(value,dict) and isinstance(value.get('name'),str) and isinstance(value.get('argument'),str):
    return {'name':value['name'],'argument':value['argument']}
 return None

def main():
 key=os.environ['ADAPTION_API_KEY']; client=Adaption(api_key=key,timeout=120,max_retries=2)
 results=[]
 for seed in SEEDS:
  world=HeldoutProtocolWorld(seed); obs=world.step(Action('inspect'))
  for step in range(3):
   want=expected(dict(obs.payload))
   response=client.responses.create(model=MODEL,input=prompt(dict(obs.payload)),instructions='No prose. Call choose_action exactly once.',tools=[TOOL],tool_choice={'type':'function','name':'choose_action'},max_tool_calls=1,max_output_tokens=120,temperature=0,store=False)
   got=call_value(response)
   valid=got is not None; exact=valid and got==want
   results.append({'seed':seed,'step':step,'valid_function_call':valid,'exact_target':exact})
   if valid: world.step(Action(got['name'],got['argument']))
   obs=world.step(Action('inspect'))
 out={'mode':'live_qwen_stack_tool_eval','model':MODEL,'calls':len(results),'valid_function_call':sum(x['valid_function_call'] for x in results),'exact_target':sum(x['exact_target'] for x in results),'results':results,'raw_model_outputs_saved':False,'api_key_printed':False}
 OUT.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps({k:out[k] for k in ['model','calls','valid_function_call','exact_target']},sort_keys=True))
if __name__=='__main__': main()
