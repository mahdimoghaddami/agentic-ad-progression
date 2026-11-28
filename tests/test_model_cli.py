import contextlib
import io
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from agentic_ad.cli import main
from agentic_ad.cli import config_default
from agentic_ad.engine import replay
from agentic_ad.scenarios import scenario
from agentic_ad.providers import OllamaProvider
import json

class ModelSelectionTests(unittest.TestCase):
    def test_model_override_preserves_planning_budget(self):
        with patch('sys.argv', ['agentic_ad', 'demo', '--provider', 'ollama', '--model', 'qwen2.5:3b',
                                '--scenario', 'changing', '--planning', '--max-steps', '2', '--out', 'unused.sqlite']), \
             patch('agentic_ad.engine.replay', return_value={}) as replay, contextlib.redirect_stdout(io.StringIO()):
            main()
        events, config, output = replay.call_args.args
        self.assertEqual(config['provider']['options']['model'], 'qwen2.5:3b')
        self.assertEqual(config['planning']['max_steps'], 2)
        self.assertEqual(config['peer_rounds'], 1)
        self.assertEqual(len(events), 6)
        self.assertNotIn('think', config['provider']['options'])

    def test_preferred_demo_defaults(self):
        with patch('sys.argv', ['agentic_ad', 'demo', '--provider', 'ollama', '--out', 'unused.sqlite']), \
             patch('agentic_ad.engine.replay', return_value={}) as replay, contextlib.redirect_stdout(io.StringIO()):
            main()
        config = replay.call_args.args[1]
        self.assertEqual(config['provider']['options']['model'], 'qwen3:4b')
        self.assertIs(config['provider']['options']['think'], False)
        self.assertEqual(config['planning']['max_steps'], 4)

    def test_summary_exposes_stops_and_reviews(self):
        config = config_default('mock')
        config['planning'] = {'enabled': True, 'mode': 'rules', 'max_steps': 2}
        with tempfile.TemporaryDirectory() as temp:
            result = replay(scenario('changing'), config, Path(temp)/'run.sqlite')
        self.assertEqual(result['planning_stops'], {'rule_stop': 3})
        self.assertEqual(result['review_forecasts'], 2)

    def test_thinking_toggle_only_sent_when_configured(self):
        report = {'summary':'ok', 'evidence_ids':[], 'concerns':[], 'request_review':False}
        for setting in (None, False, True):
            with patch('agentic_ad.providers.post', return_value={'message':{'content':json.dumps(report)}}) as call:
                OllamaProvider(think=setting).report('lead', {'evidence':[]})
            body = call.call_args.args[1]
            if setting is None: self.assertNotIn('think', body)
            else: self.assertIs(body['think'], setting)

if __name__ == '__main__': unittest.main()
