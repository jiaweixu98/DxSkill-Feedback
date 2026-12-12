"""Load official text tokenizer assets without upgrading the native NLP stack."""
import json
from pathlib import Path
from transformers import AutoTokenizer, PreTrainedTokenizerFast


def load_text_tokenizer(directory):
    root=Path(directory)
    from local_experiment.settings import MODEL
    if not MODEL.startswith('google/gemma'):
        return AutoTokenizer.from_pretrained(directory)
    config=json.loads((root/'tokenizer_config.json').read_text())
    # Gemma 4's config uses extra_special_tokens as a list, whereas the native
    # transformers 4.51 stack expects a dict. The tokenizer.json already contains
    # these tokens. Load that exact backend and official Jinja template directly.
    return PreTrainedTokenizerFast(tokenizer_file=str(root/'tokenizer.json'),
        chat_template=(root/'chat_template.jinja').read_text(),
        **{k:config[k] for k in ('bos_token','eos_token','pad_token','unk_token') if k in config})
