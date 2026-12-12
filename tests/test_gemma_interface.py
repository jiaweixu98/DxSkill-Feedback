"""Verify opt-in tool schemas and unchanged strict skill validation."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from clinical_skill_loop.learning.library import apply_proposal
from clinical_skill_loop.learning.reflection import reflection_patch
from clinical_skill_loop.agent.settings import HarnessSettings
from clinical_skill_loop.experiments.config import load_config

class GemmaInterfaceTests(unittest.TestCase):
    def test_only_gemma_selects_explicit_interface(self):
        for model, explicit in [('google/gemma-4-12B-it',True),('Qwen/Qwen3-30B-A3B-Instruct-2507-FP8',False)]:
            patch=reflection_patch(Path('/tmp/synthetic'), 'http://127.0.0.1:8027/v1',HarnessSettings(model=model), 'Synthetic prompt')
            args=patch[-1]['insert'][-1]['config']['args']
            self.assertEqual('--explicit-interface' in args,explicit)
    def test_extra_fields_stay_rejected_and_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'source';source.mkdir()
            with self.assertRaisesRegex(ValueError,'title'):
                apply_proposal(source,root/'bad',{'rationale':'reason','changes':[],'title':'invalid'})
            self.assertFalse((root/'bad').exists())
    def test_description_reports_actual_limit_without_relaxing_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.mkdir()
            with self.assertRaisesRegex(ValueError,'501 characters'):
                apply_proposal(source,root/'bad',{'rationale':'reason','changes':[{'action':'upsert','name':'test','description':'x'*501,'body':'body'}]})
    def test_configs_pin_phase_budgets_and_repaired_prompt(self):
        for phase,context in [('learning',16384),('feedback',65536),('evaluation',32768)]:
            config=load_config(Path('configs/gemma')/f'{phase}.toml')
            self.assertEqual(config.agent.context_window,context)
            self.assertEqual(config.agent.max_tokens,8192)
            self.assertIsNone(config.agent.reasoning_effort)
            if phase=='feedback':self.assertIn('offset=6000',config.prompt_template)
    @unittest.skipUnless(importlib.util.find_spec('mcp'), 'MCP dependency required')
    def test_real_mcp_schema_requires_offset_and_restricts_proposal(self):
        import asyncio
        from mcp.server.fastmcp import FastMCP
        from clinical_skill_loop.learning.interface import explicit_annotations
        def read_case(position:int,offset:int=0)->dict:return {}
        def validate_skills(proposal:dict)->dict:return {}
        server=FastMCP('synthetic')
        for function in [read_case,validate_skills]:
            explicit_annotations(function);server.tool()(function)
        schemas={tool.name:tool.inputSchema for tool in asyncio.run(server.list_tools())}
        self.assertEqual(set(schemas['read_case']['required']),{'position','offset'})
        proposal=schemas['validate_skills']['properties']['proposal']
        self.assertEqual(set(proposal['required']),{'changes'})
        self.assertIs(proposal['additionalProperties'],False)

if __name__=='__main__':unittest.main()
