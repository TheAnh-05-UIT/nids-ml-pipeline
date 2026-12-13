"""Fail-closed readiness tests for the mounted NIDS CNN adapter."""
from pathlib import Path
import base64
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from nids_ml.adapters.swarm.readiness import ClientReadiness, ready_witness
from nids_ml.adapters.swarm.controller import CNNController, ControllerConfig
from swop.controller import Controller


class ClientReadyTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.cfg = {'run_id':'a'*32, 'job_id':'nids-batch-'+'a'*32, 'catalog_id':'sha256:'+'b'*64,
                    'model_id':'sha256:'+'c'*64, 'peers':{'sl-a':'http://a','sl-b':'http://b'},
                    'pilot':{'memberships':{'sl-a':'e'*64,'sl-b':'f'*64}}}
        self.initial = 'd'*64
        self.journal = Mock()
        self.ready = ClientReadiness(self.cfg, self.initial, self.journal, clock=lambda:self.now)
        self.ready.open('epoch-one', 10)
        self.records = [ready_witness(self.cfg,p,'epoch-one',self.initial) for p in ('sl-a','sl-b')]

    def test_zero_one_and_two_distinct_clients(self):
        self.assertFalse(self.ready.complete())
        self.ready.accept(self.records[0])
        self.assertFalse(self.ready.complete())
        with self.assertRaisesRegex(ValueError,'READY_DUPLICATE'):
            self.ready.accept(self.records[0])
        self.ready.accept(self.records[1])
        self.assertTrue(self.ready.complete())
        self.ready.seal()
        with self.assertRaisesRegex(ValueError,'READY_CLOSED'):
            self.ready.accept(self.records[1])

    def test_all_wrong_bindings_rejected_without_state_change(self):
        for field in ('job_id','client_id','peer_id','catalog_id','model_id','sn_instance_id',
                      'session_nonce','initial_tensor_sha256','run_id','membership_sha256'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.ready.accept(dict(self.records[0], **{field:'invalid'}))
        self.assertFalse(self.ready.complete())

    def test_readiness_expires_before_round(self):
        self.ready.accept(self.records[0])
        self.now = 10
        with self.assertRaisesRegex(ValueError,'CLIENT_READY_TIMEOUT'):
            self.ready.accept(self.records[1])
        with self.assertRaisesRegex(ValueError,'CLIENT_READY_TIMEOUT'):
            self.ready.complete()

    def test_scheduler_gates_create_until_both_witnesses_and_keeps_round_budget(self):
        scenario=self
        ready=ClientReadiness(self.cfg,self.initial,self.journal,clock=lambda:self.now)
        cfg=ControllerConfig('http://sn',self.cfg['peers'],{'sl-a':375,'sl-b':375},
                             self.cfg['job_id'],self.cfg['model_id'],'pinned',self.cfg['run_id'],(1,),round_timeout=600)
        events=[]
        def tick(delay):
            scenario.now+=delay
            if len(ready.items)==0:
                ready.accept(scenario.records[0])
            elif len(ready.items)==1:
                self.assertNotIn('create',events)
                ready.accept(scenario.records[1])
        c=CNNController(cfg,self.journal,Mock(),clock=lambda:self.now,sleep=tick,readiness=ready)
        c.epoch='epoch-one';c.initial_tensor_sha=self.initial
        c._health=Mock();c._current=Mock(return_value=None);c._peers_live=Mock(return_value=True)
        c._session=Mock(return_value={'round':None,'committed':{'version':0}})
        def create(rid,deadline):
            self.assertTrue(ready.sealed)
            self.assertEqual(len(ready.items),2)
            events.append('create')
            return True
        c._create=create
        c._wait_complete=Mock(side_effect=lambda rid,base,deadline:
            {'global_sha256':'global'} if deadline-self.now==600 else self.fail('changed round deadline'))
        with patch.object(Controller,'_boundary',return_value=True):
            self.assertEqual(c.run()['status'],'PASS')
        self.assertEqual(events,['create'])

    def test_peer_loss_and_timeout_do_not_open_round(self):
        cfg=ControllerConfig('http://sn',self.cfg['peers'],{'sl-a':375,'sl-b':375},
                             self.cfg['job_id'],self.cfg['model_id'],'pinned',self.cfg['run_id'],(1,))
        for peer_alive,error in [(False,'READY_PEER_LOST'),(True,'CLIENT_READY_TIMEOUT')]:
            with self.subTest(error=error):
                self.now=0
                ready=ClientReadiness(self.cfg,self.initial,self.journal,clock=lambda:self.now)
                def sleep(_): self.now=950
                c=CNNController(cfg,self.journal,Mock(),clock=lambda:self.now,sleep=sleep,readiness=ready)
                c.epoch='epoch-one';c.initial_tensor_sha=self.initial
                c._health=Mock();c._current=Mock(return_value=None);c._peers_live=Mock(return_value=peer_alive)
                c._session=Mock(return_value={'round':None,'committed':{'version':0}})
                c._create=Mock()
                with patch.object(Controller,'_boundary',return_value=True),self.assertRaisesRegex(ValueError,error):
                    c.run()
                c._create.assert_not_called()

    def test_existing_sl_rejects_update_at_round_deadline(self):
        import numpy as np
        from nids_ml.adapters.swarm.contract import CNNTemplate,context,encode_weights,sha
        from sl_runtime.exchange_state import ExchangeState
        from sl_runtime.model_data import ExchangeError
        model=CNNTemplate()
        weights=tuple(np.zeros(shape,dtype='<f4') for _,shape in model.tensors)
        raw=encode_weights(weights,template=model)
        node=ExchangeState('sl-a',('sl-a','sl-b'),raw,'test-ready',model,600,clock=lambda:self.now)
        node.observe(SimpleNamespace(round_id=1,instance_id='epoch-one',participants=('sl-a','sl-b'),
            status='waiting',ready_peers=()),'epoch-one',{'sl-a','sl-b'})
        upload=encode_weights(weights,6,context('epoch-one',1,'sl-a','local'),template=model)
        payload=dict(node.common(),producer_peer_id='sl-a',samples=375,weights_sha256=sha(upload),
                     weights_b64=base64.b64encode(upload).decode())
        self.now=600
        with self.assertRaisesRegex(ExchangeError,'ROUND_TIMEOUT'):
            node.update(payload,True)
        self.assertEqual(node.session()['round']['received_peers'],[])

    def test_client_sends_ready_only_after_loading_bootstrap_and_matching_exact_ids(self):
        import numpy as np
        from nids_ml.adapters.swarm.batch_client import send_ready
        from nids_ml.adapters.swarm.batch_data import CatalogTemplate
        from nids_ml.adapters.swarm.contract import encode_weights,sha,validate_artifact
        from nids_ml.labeling.contracts import canonical_bytes
        spec=CatalogTemplate(self.cfg['catalog_id'])
        weights=tuple(np.zeros(shape,dtype='<f4') for _,shape in spec.tensors)
        raw=encode_weights(weights,template=spec)
        expected=validate_artifact(raw,template=spec)[2]
        rows=[(1,'h','g',0,'Normal'),(2,'s','t',1,'DDoS_TCP')]
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)
            initial=target/'initial.iutfw';initial.write_bytes(raw)
            cfg=dict(self.cfg,model_id=spec.identity,initial_weights=str(initial),initial_sha256=sha(raw),
                     controller_url='http://controller',request_timeout=1,
                     samples={'sl-a':2},pilot={'memberships':{'sl-a':sha(canonical_bytes(rows))}})
            trainer=SimpleNamespace(spec=spec,trainer=SimpleNamespace(np=np),
                set_weights=Mock(),get_weights=lambda:weights)
            reader=SimpleNamespace(client=0,index=target/'fixture.sqlite',selection=lambda *_:('1=1',[]))
            import contextlib
            db=Mock();db.execute.return_value.fetchall.return_value=rows
            session=dict(protocol_version=1,job_id=cfg['job_id'],sn_instance_id='epoch-one',peer_id='sl-a',
                         participants=['sl-a','sl-b'],model_id=spec.identity,round=None,
                         committed=dict(version=0,round_id=None,aggregator=None,weights_sha256=sha(raw),
                                        weights_b64=base64.b64encode(raw).decode()))
            witness=ready_witness(cfg,'sl-a','epoch-one',expected)
            with patch('nids_ml.adapters.swarm.batch_client.readonly',return_value=contextlib.nullcontext(db)):
                with patch('nids_ml.adapters.swarm.batch_client.http_request',
                           side_effect=[(200,session),(200,{'protocol_version':1,'ready_accepted':True})]) as req:
                    send_ready(cfg,'sl-a','epoch-one',trainer,[reader,reader],target,0)
                    self.assertEqual(req.call_args.args,('POST','http://controller','/v1/controller/receipts',witness,1))
                    self.assertTrue((target/'client-ready.json').is_file())
                with patch('nids_ml.adapters.swarm.batch_client.http_request',return_value=(200,session)) as req:
                    db.execute.return_value.fetchall.return_value=rows[:1]
                    with self.assertRaisesRegex(ValueError,'READY_EXACT_ROUND_MEMBERSHIP'):
                        send_ready(cfg,'sl-a','epoch-one',trainer,[reader,reader],target,0)
                    self.assertEqual(req.call_count,1)
