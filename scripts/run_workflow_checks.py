"""Repeatable offline scenario matrix. Mock agents do not measure LLM reasoning."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentic_ad.cli import config_default
from agentic_ad.engine import replay
from agentic_ad.scenarios import scenario
from agentic_ad.trace import export_trace
from agentic_ad.evaluation import evaluate

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root = Path(args.out); root.mkdir(parents=True, exist_ok=False)
    result = {}
    for name in ('basic', 'changing', 'missing_dti'):
        for mode in ('off', 'rules', 'mock_planner'):
            cfg = config_default('mock')
            cfg['planning'] = {'enabled': mode != 'off', 'mode': 'rules' if mode == 'rules' else 'llm', 'max_steps': 2}
            key = name+'_'+mode
            path = root/(key+'.sqlite')
            result[key] = replay(scenario(name), cfg, path)
            export_trace(path, root/(key+'_trace'))
            (root/(key+'.metrics.json')).write_text(json.dumps(evaluate(path), indent=2), encoding='utf-8')
            print(f'Completed {len(result)}/9: {key}', flush=True)
    (root/'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result

if __name__ == '__main__': main()
