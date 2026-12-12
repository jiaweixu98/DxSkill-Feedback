import json,tempfile,threading,unittest,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
from clinical_skill_loop.agent.harness import run_case,HarnessSettings
from clinical_skill_loop.experiments.config import load_config
from test_clinical import synthetic_case
import importlib.util
@unittest.skipUnless(importlib.util.find_spec('deepseek_harness'), 'Install baseline extra')
class UnlimitedHarnessIntegrationTests(unittest.TestCase):
 def test_real_harness_budget(self):
  class Handler(BaseHTTPRequestHandler):
   def do_POST(self):
    p=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
    count=sum(m['role']=='tool' for m in p['messages'])
    if count<24:
     delta={'role':'assistant','tool_calls':[{'index':0,'id':f'call{count}','type':'function','function':{'name':'mcp__clinical__physical_examination','arguments':'{}'}}]};finish='tool_calls'
    else:delta={'role':'assistant','content':'{"diagnosis":"appendicitis"}'};finish='stop'
    self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
    for d,f in [(delta,None),({},finish)]:
     self.wfile.write(('data: '+json.dumps({'id':'synthetic','object':'chat.completion.chunk','created':1,'model':'synthetic','choices':[{'index':0,'delta':d,'finish_reason':f}]})+'\n\n').encode())
    self.wfile.write(b'data: [DONE]\n\n')
   def log_message(self,*args):pass
  server=HTTPServer(('127.0.0.1',0),Handler);th=threading.Thread(target=server.serve_forever,daemon=True);th.start()
  try:
   with tempfile.TemporaryDirectory() as tmp:
    for unlimited in [False,True]:
     result=run_case(synthetic_case('BUDGET'),Path(tmp)/str(unlimited),f'http://127.0.0.1:{server.server_port}/v1',HarnessSettings(model='synthetic',reasoning_effort=None,unlimited_steps=unlimited,timeout_seconds=60))
     if unlimited:self.assertEqual(result['status'],'completed',result);self.assertGreater(result['steps'],20)
     else:self.assertEqual(result['error_type'],'StepBudgetExceeded',result)
  finally:server.shutdown();th.join();server.server_close()
if __name__=='__main__':unittest.main()
