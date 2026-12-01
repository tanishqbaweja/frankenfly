"""Whole-brain leaky integrate-and-fire (LIF) simulator for the fruit fly connectome, in PyTorch (GPU or CPU).

Model and constants are Shiu et al. 2024 (Nature 634, 210-219), as coded in github.com/philshiu/Drosophila_brain_model
model.py (commit 91bdd1e, read 2026-11-01):
    dv/dt = (v0 - v + g) / t_mbr     (unless refractory)
    dg/dt = -g / tau                  (unless refractory)
    spike when v > v_th; then v = v_rst, g = 0; refractory t_rfc (0 for Poisson-driven neurons, as Shiu's poi())
    a spike adds w = (signed synapse count) * w_syn to the target's g after the delay t_dly
    Poisson input: v += w_syn * f_poi (= 68.75 mV) with probability rate * dt per step (Brian2 PoissonInput, N = 1)
    v0 = v_rst = -52 mV, v_th = -45 mV, t_mbr = 20 ms, tau = 5 ms, t_rfc = 2.2 ms, t_dly = 1.8 ms, w_syn = 0.275 mV,
    f_poi = 250; every neuron and every connection of the Shiu data files.

Brian2's step order is kept (state update -> threshold -> synaptic delivery and Poisson input -> reset), and so are its
conditional writes: v and g are frozen while refractory, and input arriving while a neuron is refractory, or on the step
it spikes, is dropped. Integration is exact (Brian2 method 'linear'). Steps: refractory = Brian2 timestep(t_rfc, dt),
delay = round(t_dly / dt).

Speed trick (exact, not an approximation): every synapse has the same delay of D steps, so the synaptic input for the
next D steps depends only on spikes that already happened. The simulator advances D steps at a time ("chunk"): one fused
kernel (torch.compile) runs all D neuron steps and returns each neuron's spikes as a bit mask; then the chunk's spikes are
delivered into the input buffer for the next chunk in one go, either event-driven ('event': only the out-rows of
neurons that spiked are touched) or as one sparse x dense product ('spmm'). NEST uses the same min-delay interval.
"""
import math
import os
import time

import numpy as np
import torch

SHIU = dict(v0=-52.0, v_rst=-52.0, v_th=-45.0, t_mbr=20.0, tau=5.0, t_rfc=2.2, t_dly=1.8, w_syn=0.275, f_poi=250.0)
CAP = 1 << 20  # "steps since last spike" saturates here


def timestep(t, dt):
    """Brian2's timestep(): int((t + 1e-3 * dt) / dt)."""
    return int((t + 1e-3 * dt) / dt)


def delay_steps(t, dt):
    """Brian2's spike queue rounds a delay to the nearest whole step."""
    return int(math.floor(t / dt + 0.5))


def load_shiu(path_comp, path_con):
    """Shiu data files -> (flywire ids [N], pre [E], post [E], signed synapse count [E]); index = row of path_comp."""
    import pandas as pd
    ids = pd.read_csv(path_comp, index_col=0).index.to_numpy(np.int64)
    c = pd.read_parquet(path_con, columns=['Presynaptic_Index', 'Postsynaptic_Index', 'Excitatory x Connectivity'])
    return (ids, c['Presynaptic_Index'].to_numpy(np.int64), c['Postsynaptic_Index'].to_numpy(np.int64),
            c['Excitatory x Connectivity'].to_numpy(np.int64))


_FNS = {}


def update_fn(D, dt, p, compiled):
    """The fused D-step neuron update. Returns (v, g, since, cnt, bits): bit k of bits[b, i] = neuron i of trial b
    spiked at step k of the chunk."""
    compiled = compiled and os.environ.get('SIM_COMPILE', '1') == '1'  # SIM_COMPILE=0: plain eager PyTorch
    key = (D, dt, tuple(sorted(p.items())), compiled)
    if key in _FNS:
        return _FNS[key]
    am, asyn = math.exp(-dt / p['t_mbr']), math.exp(-dt / p['tau'])
    c = p['tau'] / (p['tau'] - p['t_mbr']) * (asyn - am)  # exact solution of the linear system over one step
    v0, vr, vth, wpoi = p['v0'], p['v_rst'], p['v_th'], p['w_syn'] * p['f_poi']

    def update(v, g, since, cnt, rfc, In, kbits):
        bits = torch.zeros_like(since)
        for k in range(D):
            since = torch.clamp(since + 1, max=CAP)
            nr = since >= rfc                                      # not refractory
            v = torch.where(nr, v0 + (v - v0) * am + g * c, v)     # state update ("unless refractory")
            g = torch.where(nr, g * asyn, g)
            spk = nr & (v > vth)                                   # threshold
            ok = nr & ~spk                                         # writable this step (Brian2 conditional write)
            g = torch.where(ok, g + In[k], g)                      # synaptic delivery
            kick = (((kbits >> k) & 1) > 0) & ok                   # Poisson input
            v = torch.where(kick, v + wpoi, v)
            v = torch.where(spk, vr, v)                            # reset
            g = torch.where(spk, 0.0, g)
            since = torch.where(spk, 0, since)
            si = spk.to(torch.int32)
            cnt = cnt + si
            bits = bits | (si << k)
        return v, g, since, cnt, bits

    # SIM_DYNAMIC=1: one compile serves every batch size and network size (used on the CPU runtime, where each
    # C++ compile is slow); default: specialised per shape
    dyn = os.environ.get('SIM_DYNAMIC', '0') == '1'
    fn = torch.compile(update, fullgraph=True, dynamic=dyn) if compiled else update
    _FNS[key] = fn
    return fn


class Brain:
    """`batch` independent trials of the whole brain sharing one weight matrix.

    n, pre, post, cnt: neuron count and edge list (signed synapse counts). dtype: state (v, g, input buffer) dtype;
    w_dtype: weight storage dtype. delivery: 'event' or 'spmm'. compiled: torch.compile the neuron update."""

    def __init__(self, n, pre, post, cnt, *, dt=0.1, batch=1, device='cuda', dtype=torch.float32, w_dtype=None,
                 delivery='event', compiled=True, params=SHIU, seed=0):
        self.p, self.n, self.B, self.dt = dict(params), int(n), int(batch), float(dt)
        self.dev, self.dtype = torch.device(device), dtype
        self.w_dtype = w_dtype or dtype
        self.D, self.R = delay_steps(self.p['t_dly'], dt), timestep(self.p['t_rfc'], dt)
        assert 1 <= self.D <= 31, 'chunk bit mask holds at most 31 steps'
        self.delivery = delivery
        pre, post = np.asarray(pre, np.int64), np.asarray(post, np.int64)
        w = np.asarray(cnt, np.float64) * self.p['w_syn']
        self.nnz = len(pre)
        if delivery == 'event':  # CSR by presynaptic neuron (out-rows)
            order = np.argsort(pre, kind='stable')
            rowptr = np.zeros(self.n + 1, np.int64)
            np.cumsum(np.bincount(pre, minlength=self.n), out=rowptr[1:])
            self.rowptr = torch.from_numpy(rowptr).to(self.dev)
            self.col = torch.from_numpy(post[order].astype(np.int32)).to(self.dev)
            self.val = torch.from_numpy(w[order].astype(np.float32)).to(self.dev).to(self.w_dtype)
        elif delivery == 'spmm':  # W^T as CSR [post, pre]
            order = np.lexsort((pre, post))
            crow = np.zeros(self.n + 1, np.int64)
            np.cumsum(np.bincount(post, minlength=self.n), out=crow[1:])
            WT = torch.sparse_csr_tensor(torch.from_numpy(crow), torch.from_numpy(pre[order]),
                                         torch.from_numpy(w[order].astype(np.float32)), size=(self.n, self.n))
            self.WT = WT.to(self.dev)
            if self.w_dtype != torch.float32:
                self.WT = self.WT.to(self.w_dtype)
        else:
            raise ValueError(delivery)
        self.rfc = torch.full((self.n,), self.R, dtype=torch.int32, device=self.dev)
        self.inp = torch.zeros(0, dtype=torch.long, device=self.dev)
        self.prob = torch.zeros(self.B, 0, device=self.dev)
        self._kshift = torch.arange(self.D, dtype=torch.int32, device=self.dev).view(-1, 1, 1)
        self._karange = torch.arange(self.D, dtype=torch.int32, device=self.dev)
        self.update = update_fn(self.D, self.dt, self.p, compiled)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        self.reset()

    def reset(self):
        B, n, dev = self.B, self.n, self.dev
        if getattr(self, '_graph', None) is not None:  # keep tensor addresses: a captured CUDA graph uses them
            self.v.fill_(self.p['v0'])
            for t in (self.g, self.cnt, self.kbits, self.In, self._tgt_prev, self._maxtot, self._maxnz):
                t.zero_()
            self.since.fill_(CAP)
            self.steps = self.syn_events = self.spike_events = 0
            return
        self.v = torch.full((B, n), self.p['v0'], dtype=self.dtype, device=dev)
        self.g = torch.zeros((B, n), dtype=self.dtype, device=dev)
        self.since = torch.full((B, n), CAP, dtype=torch.int32, device=dev)
        self.cnt = torch.zeros((B, n), dtype=torch.int32, device=dev)
        self.kbits = torch.zeros((B, n), dtype=torch.int32, device=dev)
        self.In = torch.zeros((self.D, B, n), dtype=self.dtype, device=dev)
        self._touched = None
        self.steps = self.syn_events = self.spike_events = 0

    def set_inputs(self, idx, rates_hz):
        """Poisson drive into neurons idx at rates_hz (scalar, [M] or [B, M]); their refractory period becomes 0."""
        self.rfc[self.inp] = self.R
        self.kbits[:, self.inp] = 0
        self.inp = torch.as_tensor(np.asarray(idx, np.int64), device=self.dev)
        self.rfc[self.inp] = 0
        self.set_rates(rates_hz)

    def set_rates(self, rates_hz):
        r = torch.as_tensor(rates_hz, dtype=torch.float32, device=self.dev)
        p = torch.broadcast_to(r * (self.dt * 1e-3), (self.B, self.inp.numel()))
        if self.prob.shape == p.shape:
            self.prob.copy_(p)  # in place: a captured CUDA graph reads this tensor
        else:
            self.prob = p.contiguous()

    def silence(self, idx):
        """Shiu's silence(): weights of all synapses from these neurons set to 0 (event delivery only)."""
        for i in np.asarray(idx, np.int64):
            self.val[int(self.rowptr[i]):int(self.rowptr[i + 1])] = 0

    def _poisson(self):
        M = self.inp.numel()
        if M == 0:
            return
        gen = None if getattr(self, '_static', False) else self.gen  # graph mode: default generator (graph-safe)
        ev = torch.rand((self.D, self.B, M), generator=gen, device=self.dev) < self.prob
        self.kbits[:, self.inp] = (ev.to(torch.int32) << self._kshift).sum(0, dtype=torch.int32)

    def _deliver(self, bits):
        D, B, N, dev = self.D, self.B, self.n, self.dev
        if self.delivery == 'spmm':
            X = ((bits.unsqueeze(0) >> self._kshift) & 1).to(self.WT.dtype).reshape(D * B, N).t().contiguous()
            Y = torch.sparse.mm(self.WT, X)  # [N, D*B]
            self.In.copy_(Y.t().reshape(D, B, N))
            return
        if self._touched is not None:  # the chunk just run has consumed these entries: zero them again
            self.In.view(-1).index_fill_(0, self._touched, 0)
            self._touched = None
        flat = bits.view(-1).nonzero().squeeze(1)          # b*N + i of neurons that spiked in this chunk
        if flat.numel() == 0:
            return
        bw = bits.view(-1)[flat]
        jj, kk = (((bw.unsqueeze(1) >> self._karange) & 1) > 0).nonzero(as_tuple=True)  # one row per spike
        f = flat[jj]
        i = f % N
        base = (kk.long() * B + f // N) * N                  # flat offset of In[k, b, :]
        st = self.rowptr[i]
        ln = self.rowptr[i + 1] - st
        tot = int(ln.sum())
        self.spike_events += int(f.numel())
        if tot == 0:
            return
        self.syn_events += tot
        rep = torch.repeat_interleave(torch.arange(f.numel(), device=dev), ln, output_size=tot)
        off = torch.cumsum(ln, 0) - ln
        pos = st[rep] + (torch.arange(tot, device=dev) - off[rep])
        tgt = base[rep] + self.col[pos].long()
        self.In.view(-1).index_add_(0, tgt, self.val[pos].to(self.dtype))
        self._touched = tgt

    def run(self, t_ms, record=None):
        """Advance about t_ms (whole chunks of D steps). record: neuron indices whose spikes are returned as a bool
        tensor [steps, B, len(record)]."""
        nch = max(1, int(round(t_ms / (self.D * self.dt))))
        rec = [] if record is not None else None
        ridx = torch.as_tensor(np.asarray(record, np.int64), device=self.dev) if record is not None else None
        for _ in range(nch):
            self._poisson()
            self.v, self.g, self.since, self.cnt, bits = self.update(self.v, self.g, self.since, self.cnt, self.rfc,
                                                                     self.In, self.kbits)
            self._deliver(bits)
            if rec is not None:
                rec.append(bits[:, ridx])
            self.steps += self.D
        if rec is None:
            return None
        r = torch.stack(rec)  # [nch, B, nr]
        return ((r.unsqueeze(1) >> self._kshift.view(1, -1, 1, 1)) & 1).bool().reshape(nch * self.D, self.B, -1)

    # ---------------------------------------------------------------------------------------- CUDA-graph mode
    # Same model, but the event-driven delivery uses fixed-size buffers (at most KS spiking neurons and CAPE synaptic
    # events per chunk; overflow is detected, see overflow()), so G whole chunks are captured once as a CUDA graph and
    # replayed: no host round trip and almost no launch overhead per chunk.
    def _deliver_static(self, bits):
        D, B, N = self.D, self.B, self.n
        In2 = self.In.view(D, B * N)
        In2.index_fill_(1, self._tgt_prev, 0)                # the chunk just run consumed these entries
        bflat = torch.cat([bits.view(-1), self._zero1])
        nz = torch.nonzero_static(bflat, size=self._KS, fill_value=B * N).squeeze(1)
        bw = bflat[nz]
        valid = bw != 0
        i = torch.where(valid, nz % N, N)                    # padding -> dummy neuron N with an empty row
        b = torch.where(valid, nz // N, 0)
        st = self._rowptr_ext[i]
        ln = self._rowptr_ext[i + 1] - st
        cum = torch.cumsum(ln, 0)
        tot = cum[-1]
        e = self._earange
        j = torch.searchsorted(cum, e, right=True).clamp_(max=self._KS - 1)
        ve = e < tot
        pos = torch.where(ve, st[j] + e - (cum[j] - ln[j]), 0)
        tgt = b[j] * N + self.col[pos].long()
        w = torch.where(ve, self.val[pos].to(self.dtype), 0)
        src = ((bw[j].unsqueeze(0) >> self._kshift.view(-1, 1)) & 1).to(self.dtype) * w  # [D, CAPE]
        In2.index_add_(1, tgt, src)
        self._tgt_prev.copy_(tgt)
        torch.maximum(self._maxtot, tot, out=self._maxtot)
        torch.maximum(self._maxnz, valid.sum(), out=self._maxnz)

    def _chunk_static(self):
        self._poisson()
        v, g, since, cnt, bits = self.update(self.v, self.g, self.since, self.cnt, self.rfc, self.In, self.kbits)
        self.v.copy_(v)
        self.g.copy_(g)
        self.since.copy_(since)
        self.cnt.copy_(cnt)
        self._deliver_static(bits)

    def capture(self, G=6, KS=4096, CAPE=1 << 17, seed=0):
        assert self.dev.type == 'cuda' and self.delivery == 'event'
        dev = self.dev
        self._static, self._KS, self._CAPE, self._G = True, KS, CAPE, G
        self._rowptr_ext = torch.cat([self.rowptr, self.rowptr[-1:]])
        self._tgt_prev = torch.zeros(CAPE, dtype=torch.long, device=dev)
        self._earange = torch.arange(CAPE, device=dev)
        self._maxtot = torch.zeros((), dtype=torch.long, device=dev)
        self._maxnz = torch.zeros((), dtype=torch.long, device=dev)
        self._zero1 = torch.zeros(1, dtype=torch.int32, device=dev)
        self.In.zero_()
        torch.cuda.manual_seed(seed)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._chunk_static()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(G):
                self._chunk_static()
        self._graph = g
        self.reset()

    def run_graph(self, t_ms):
        n = max(1, int(round(t_ms / (self.D * self.dt * self._G))))
        for _ in range(n):
            self._graph.replay()
        self.steps += n * self._G * self.D

    def overflow(self):
        """(max spiking neurons in a chunk, KS, max synaptic events in a chunk, CAPE); overflow if max > cap."""
        return int(self._maxnz), self._KS, int(self._maxtot), self._CAPE

    def sim_ms(self):
        return self.steps * self.dt

    def rates(self):
        """Mean rate (Hz) of every neuron in every trial since reset: [B, N]."""
        return self.cnt.float() / (self.sim_ms() / 1000.0)


def sync(dev):
    if torch.device(dev).type == 'cuda':
        torch.cuda.synchronize()


def timed_run(brain, t_ms, **kw):
    sync(brain.dev)
    t0 = time.perf_counter()
    out = brain.run(t_ms, **kw)
    sync(brain.dev)
    return time.perf_counter() - t0, out
