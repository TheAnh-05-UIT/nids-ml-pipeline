"""Job-bound client initialization barrier for the two-client CNN pilot."""

from threading import Lock
import time

from nids_ml.labeling.contracts import canonical_bytes
from .contract import require, sha

CLIENT_INITIALIZATION_TIMEOUT = 900.
READY_KIND = 'nids-client-ready/1'


def ready_witness(cfg, peer, epoch, initial_tensor_sha256):
    require(peer in ('sl-a','sl-b') and peer in cfg['peers'], 'READY_PEER')
    nonce = sha(canonical_bytes([READY_KIND,cfg['run_id'],cfg['job_id'],epoch]))
    return dict(kind=READY_KIND, protocol_version=1, run_id=cfg['run_id'],
                job_id=cfg['job_id'], client_id='client-'+peer[-1], peer_id=peer,
                sn_instance_id=epoch, catalog_id=cfg['catalog_id'], model_id=cfg['model_id'],
                membership_sha256=cfg['pilot']['memberships'][peer], session_nonce=nonce,
                initial_tensor_sha256=initial_tensor_sha256)


class ClientReadiness:
    def __init__(self,cfg,initial_tensor_sha256,journal,*,clock=time.monotonic):
        self.cfg,self.initial,self.journal,self.clock=cfg,initial_tensor_sha256,journal,clock
        self.lock=Lock()
        self.epoch=None
        self.deadline=None
        self.sealed=False
        self.items={}

    def open(self,epoch,deadline):
        with self.lock:
            require(self.epoch is None and isinstance(epoch,str) and epoch, 'READY_OPEN_STATE')
            self.epoch,self.deadline=epoch,deadline
            self.journal.event('CLIENT_INITIALIZATION_STARTED',sn_instance_id=epoch,
                               budget_seconds=deadline-self.clock())

    def _active(self):
        require(self.epoch is not None and not self.sealed, 'READY_CLOSED')
        require(self.clock()<self.deadline, 'CLIENT_READY_TIMEOUT')

    def accept(self,body):
        with self.lock:
            self._active()
            require(isinstance(body,dict) and isinstance(body.get('peer_id'),str), 'READY_SCHEMA')
            peer=body['peer_id']
            expected=ready_witness(self.cfg,peer,self.epoch,self.initial)
            require(type(body.get('protocol_version')) is int and body==expected, 'READY_IDENTITY')
            require(peer not in self.items, 'READY_DUPLICATE')
            self.journal.event('CLIENT_READY',witness=expected)
            self.items[peer]=expected
            return dict(protocol_version=1,ready_accepted=True)

    def complete(self):
        with self.lock:
            self._active()
            return set(self.items)==set(self.cfg['peers'])

    def seal(self):
        with self.lock:
            self._active()
            require(set(self.items)==set(self.cfg['peers']), 'READY_PEERS_MISSING')
            self.journal.event('CLIENT_INITIALIZATION_COMPLETED',peers=sorted(self.items))
            self.sealed=True
