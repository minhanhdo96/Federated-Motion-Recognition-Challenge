"""Run: python -m unittest discover -s pytorch_starter -p 'test_*.py' -v"""
import csv
import json
import tempfile
import unittest
from pathlib import Path
import torch
from communication import MessageSizeMeter, TorchMessageCodec, BudgetExceeded
from tracker import RunTracker
from train import ActivityMLP, Config, FedAvgClient, run

class AccountingTests(unittest.TestCase):
    def test_actual_serialization_and_rejection(self):
        codec=TorchMessageCodec()
        base={'weights': torch.zeros(7)}
        payload=codec.encode(base)
        extended=codec.encode({**base,'indices':torch.arange(500),'scale':torch.tensor(.1)})
        self.assertGreater(len(extended),len(payload))
        with tempfile.TemporaryDirectory() as d:
            meter=MessageSizeMeter(2*len(payload),Path(d)/'messages.jsonl')
            for client in (1,2):
                received=meter.send(payload,direction='download',client_id=client,round_id=1)
                self.assertTrue(torch.equal(codec.decode(received)['weights'],base['weights']))
            self.assertEqual(meter.total_bytes,2*len(payload))
            self.assertEqual(meter.remaining_bytes,0)
            with self.assertRaises(BudgetExceeded):
                meter.send(b'x',direction='upload',client_id=1,round_id=1)
            self.assertEqual(meter.total_bytes,2*len(payload))
            self.assertEqual(meter.message_count,2)
            self.assertEqual(meter.rejected_messages,1)
            self.assertEqual(len(Path(d,'messages.jsonl').read_text().splitlines()),2)

    def test_checkpoint_never_uses_over_budget_model(self):
        with tempfile.TemporaryDirectory() as d:
            tracker=RunTracker(Path(d)/'run',{},100,fractions=(.25,.5,1.))
            model=torch.nn.Linear(1,1,bias=False)
            for round_id,nbytes in enumerate([0,20,40,60]):
                with torch.no_grad(): model.weight.fill_(round_id)
                tracker.record_round(model,{'round':round_id,'communication_bytes':nbytes})
            result=tracker.finish(MessageSizeMeter(100),'max_rounds',1.)
            manifest=result['checkpoints']
            self.assertEqual(manifest['budget_01']['metrics']['round'],1)
            self.assertEqual(manifest['budget_02']['metrics']['round'],2)
            self.assertEqual(manifest['budget_03']['metrics']['round'],3)
            saved=torch.load(Path(d)/'run'/manifest['budget_01']['file'],weights_only=True)
            self.assertEqual(saved['model_state_dict']['weight'].item(),1.)

    def test_round_cost_shape_is_value_independent(self):
        codec=TorchMessageCodec(); model=ActivityMLP()
        state={k:v.detach().clone() for k,v in model.state_dict().items()}
        payload=codec.encode({'model':state,'num_examples':300})
        changed={k:torch.randn_like(v) for k,v in state.items()}
        self.assertEqual(len(payload),len(codec.encode({'model':changed,'num_examples':300})))

    def test_tier_allowances_and_partial_batches(self):
        for allowance in (350, 700, 1750):
            client = FedAvgClient(1, torch.randn(65, 561), torch.zeros(65, dtype=torch.long), Config(local_work_mode='allowance'))
            _, steps, examples = client.fit(ActivityMLP().state_dict(), allowance)
            self.assertEqual(examples, allowance)
            self.assertGreater(steps, 0)
        client = FedAvgClient(1, torch.randn(65, 561), torch.zeros(65, dtype=torch.long), Config(local_work_mode='allowance',work_fraction=.5))
        _, _, examples = client.fit(ActivityMLP().state_dict(), 350)
        self.assertEqual(examples, 175)

    def test_default_is_exactly_one_epoch(self):
        for n, allowance in ((392, 400), (341, 700), (302, 1750)):
            client = FedAvgClient(1, torch.randn(n, 561), torch.zeros(n, dtype=torch.long), Config())
            _, steps, examples = client.fit(ActivityMLP().state_dict(), allowance)
            self.assertEqual(examples, n)
            self.assertEqual(steps, (n + 63) // 64)

    def test_invalid_work_fraction_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            for fraction in (0, 1.1):
                with self.assertRaises(ValueError):
                    run(Path(d), Path(d) / 'run', Config(work_fraction=fraction))

    def test_zero_budget_saves_initial_model_and_valid_predictions(self):
        data=Path(__file__).resolve().parents[1]
        if not (data/'train.npz').exists(): self.skipTest('HAR arrays not installed')
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'run'
            result=run(data,out,Config(rounds=2,budget_bytes=0))
            self.assertEqual(result['stop_reason'],'communication_budget')
            self.assertEqual(result['communication']['total_bytes'],0)
            self.assertEqual(result['final_metrics']['round'],0)
            self.assertEqual(len(result['checkpoints']),4)
            self.assertTrue((out/'submission.csv').is_file())
            with self.assertRaises(FileExistsError):
                RunTracker(out,{},100)

if __name__=='__main__': unittest.main()
