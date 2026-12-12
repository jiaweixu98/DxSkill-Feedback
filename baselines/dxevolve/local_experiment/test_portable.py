"""No generation: official tokenizer assets, parser prompt, and strict updates."""
import os
import unittest
from local_experiment.tokenizer import load_text_tokenizer
from models.models import CustomLLM, split_tagged_chat_to_messages
from local_experiment.run_fixed import TAGS

class PortableTests(unittest.TestCase):
    def test_official_chat_template_non_thinking(self):
        tokenizer=load_text_tokenizer(os.environ['DXEVOLVE_TOKENIZER'])
        messages=[{'role':'system','content':'Synthetic instruction.'},{'role':'user','content':'Synthetic history.'}]
        rendered=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
        self.assertTrue(ids)
        self.assertEqual(tokenizer.encode(rendered,add_special_tokens=False),ids)
        if 'gemma' in os.environ.get('DXEVOLVE_MODEL', 'google/gemma-4-12B-it'):
            self.assertTrue(rendered.rstrip().endswith('<|channel>thought\n<channel|>'))
    def test_native_adapter_requests_non_thinking_and_bounded_output(self):
        from types import SimpleNamespace
        from local_experiment.settings import MODEL
        llm=CustomLLM(model_name=MODEL,tags=TAGS,max_context_length=32768,seed=100,
            use_vllm=True,model=None,generator=None,tokenizer=None)
        llm.load_model(MODEL)
        seen=[]
        def create(**kwargs):
            seen.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='Synthetic answer.'))])
        llm.model=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        os.environ['DXEVOLVE_MAX_OUTPUT']='8192'
        os.environ['DXEVOLVE_SERVER_CONTEXT']='32768'
        prompt=TAGS['user_tag_start']+'Synthetic history.'+TAGS['user_tag_end']+TAGS['ai_tag_start']
        self.assertEqual(llm._call(prompt,stop=[]),'Synthetic answer.')
        self.assertEqual(seen[0]['max_tokens'],8192)
        self.assertEqual(seen[0]['seed'],100)
        self.assertIs(seen[0]['extra_body']['chat_template_kwargs']['enable_thinking'],False)
    def test_internal_tags_become_messages(self):
        text=TAGS['system_tag_start']+'Rule.'+TAGS['system_tag_end']+TAGS['user_tag_start']+'History.'+TAGS['user_tag_end']+TAGS['ai_tag_start']
        messages=split_tagged_chat_to_messages(text,TAGS)
        self.assertEqual([m['role'] for m in messages[:2]],['system','user'])
        self.assertEqual(messages[1]['content'],'History.')

if __name__=='__main__': unittest.main()
