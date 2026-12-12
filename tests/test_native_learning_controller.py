"""Exercise the real learning controller, Harness, publication, resume and audit."""
import contextlib
import importlib.util
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch
from clinical_skill_loop.experiments import learning
from scripts.evaluation import audit_learning
from harness_sync import wait_for_tool_result
from test_clinical import synthetic_case
from test_dual_model import serving


@unittest.skipUnless(importlib.util.find_spec('deepseek_harness'), 'Install baseline extra')
class NativeLearningControllerTests(unittest.TestCase):
    def test_two_cases_resume_and_full_offline_audit(self):
        self.run_controller("score-gold-trajectory")

    def test_guideline_learning_resume_and_full_offline_audit(self):
        self.run_controller("score-gold-guideline-trajectory")

    def run_controller(self, feedback_mode):
        requests = []
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                requests.append(data)
                messages = data['messages']
                tools = {t['function']['name'] for t in data['tools']}
                existing = any('`synthetic-rule`:' in str(m.get('content')) for m in messages if m['role']=='user')
                count = sum(m['role']=='tool' for m in messages)
                if 'mcp__feedback__read_case' in tools:
                    initial = next(str(m['content']) for m in messages if m['role']=='user' and 'Reflect on completed' in str(m['content']))
                    position = 1 if 'position 1.' in initial else 0
                    offsets = [0]
                    for message in messages:
                        if message['role'] != 'tool':continue
                        try: evidence = json.loads(message['content'])
                        except (ValueError, TypeError):continue
                        if isinstance(evidence,dict) and 'trajectory' in evidence and evidence.get('next_offset') is not None:
                            offsets.append(evidence['next_offset'])
                    actions = [('mcp__feedback__read_case', {'position':position,'offset':offset}) for offset in offsets]
                    if existing: actions.append(('skill', {'name':'synthetic-rule'}))
                    actions += [('mcp__feedback__validate_skills', {'proposal':{'changes':[{
                        'action':'upsert','name':'synthetic-rule','description':'Synthetic test rule',
                        'body':'Synthetic body ' + str(position) + 'x'*33000}]}}),
                        ('mcp__feedback__submit_skills',{'validation_id':'attempt-0001'})]
                    final = 'Submitted.'
                else:
                    actions = [('skill',{'name':'synthetic-rule'})] if existing else []
                    final = '{"diagnosis":"appendicitis","treatment":"synthetic"}'
                if count < len(actions):
                    name,args = actions[count]
                    if count and actions[count - 1][0] == 'skill':
                        wait_for_tool_result(output / f'steps/{position:04d}/reflection', messages[-1]['tool_call_id'])
                    delta = {'role':'assistant','tool_calls':[{'index':0,'id':f'call_{count}',
                        'type':'function','function':{'name':name,'arguments':json.dumps(args)}}]}
                    finish = 'tool_calls'
                else: delta,finish = {'role':'assistant','content':final},'stop'
                self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
                for content,reason in [(delta,None),({},finish)]:
                    self.wfile.write(('data: '+json.dumps({'id':'synthetic','object':'chat.completion.chunk',
                        'created':1,'model':'synthetic','choices':[{'index':0,'delta':content,'finish_reason':reason}]})+'\n\n').encode())
                self.wfile.write(b'data: [DONE]\n\n')
            def log_message(self,*args):pass
        server=HTTPServer(('127.0.0.1',0),Handler); thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                r=Path(tmp); port=server.server_port; endpoint=f'http://127.0.0.1:{port}/v1'
                (r/'prompt.md').write_text('Synthetic test {{max_steps}}')
                (r/'config.toml').write_text('model_revision="fixed"\nprompt="prompt.md"\n[agent]\nmodel="synthetic"\ncontext_window=65536\nreasoning_effort="none"\n')
                cases=[{'admission_id':str(i),'patient_id':str(i),'pathology':'appendicitis'} for i in range(2)]
                (r/'split.json').write_text(json.dumps({'archive_sha256':'synthetic','train':cases,'holdout':[]}))
                (r/'serving.json').write_text(json.dumps(serving('synthetic',port,65536,False)))
                output=r/'run'
                args=['learning',str(r/'archive.zip'),'--split',str(r/'split.json'),
                    '--config',str(r/'config.toml'),'--feedback-config',str(r/'config.toml'),
                    '--serving-manifest',str(r/'serving.json'),'--endpoint',endpoint,
                    '--feedback-mode',feedback_mode,'--output',str(output),'--stop-after','1']
                with patch('sys.argv',args), patch.object(learning,'validate_split'), \
                     patch.object(learning,'ObservationRepository') as repository,contextlib.redirect_stdout(io.StringIO()):
                    repository.return_value.get.return_value=synthetic_case('controller')
                    learning.main()
                    original=(output/'steps/0000/step.json').read_bytes()
                    args[-1]='2';args.append('--resume');learning.main()
                    self.assertEqual((output/'steps/0000/step.json').read_bytes(),original)
                    steps=json.loads((output/'steps.json').read_text())
                    self.assertEqual([s['update_status'] for s in steps],['accepted','accepted'])
                    self.assertEqual([s['version_after'] for s in steps],[1,2])
                    self.assertEqual(json.loads((output/'steps/0001/solve/result.json').read_text())['tool_calls'],{'skill':1})
                    # Explicitly reject accidental resumption of the old protocol.
                    path=output/'manifest.json';saved=path.read_text();m=json.loads(saved);del m['skill_update_protocol'];path.write_text(json.dumps(m))
                    with self.assertRaises(ValueError):learning.main()
                    path.write_text(saved)
                audit_args=['audit',str(output),str(r/'archive.zip'),'--split',str(r/'split.json')]
                with patch('sys.argv',audit_args),patch.object(audit_learning,'validate_split'), \
                     patch.object(audit_learning,'verify_sources'),patch.object(audit_learning,'ObservationRepository') as repository, \
                     contextlib.redirect_stdout(io.StringIO()):
                    repository.return_value.get.return_value=synthetic_case('controller')
                    audit_learning.main()
                self.assertTrue((output/'audit.json').exists())
        finally:
            server.shutdown();thread.join();server.server_close()
