"""Evidence required for a session that failed before any model activity."""
if not __debug__:
    raise RuntimeError('Run without -O or PYTHONOPTIMIZE')


def verify_unstarted_session(result, events):
    if events:
        return False
    assert result['status'] == 'error' and result['error_type'] == 'TimeoutError'
    assert result['error'].startswith('initialize timed out waiting for DeepSeek Harness runtime')
    assert result['final_response'] == '' and result['finish_reason'] is None
    assert result['steps'] == 0 and result['tool_calls'] == {}
    assert result['usage'] == {'inputTokens': 0, 'outputTokens': 0, 'totalTokens': 0}
    return True
