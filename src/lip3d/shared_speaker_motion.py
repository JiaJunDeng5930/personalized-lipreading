"""Shared articulatory motion with Bayesian personal calibration.

Only physical phone features and motion phase enter the forward model. Every
phone transition remains available during inversion, with equal phone weights.
The personal update follows Bayesian linear regression, as in ALPaCA
(Harrison et al., 2018, arXiv:1807.08912), and is inside the query training loss.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json
import math
import time

import jiwer
import numpy as np
from scipy.special import logsumexp
import torch
from torch import nn
from torch.nn import functional as F

from .articulatory_model import feature_codebook
from .common import read_jsonl, save_json, seed_all, write_jsonl
from .data import load_motion
from .local_phone_learning import statistics
from .local_phone_learning import motion_features
from .mandarin import text_tokens
from .mandarin_temporal import build_mandarin_model


@dataclass(frozen=True)
class MotionConfig:
    personal_size: int = 4
    phases: int = 3
    hidden_ticks_per_frame: int = 4
    correlated_frames: float = 4.
    ridge: float = 30.
    history: float = 0.
    nonlinear_size: int = 0
    contrast: str = 'sequence'
    personalization: str = 'subspace'
    timing_updates: int = 0
    autoregressive: bool = False
    personal_history: bool = False


def physical_design(phases):
    book = feature_codebook()
    value = torch.tensor(book['values'], dtype=torch.float32)
    value = value[:, value.std(0) > 0]
    # Silence is an observed non-speech state; it is not another IPA token.
    phone = torch.cat([torch.zeros(1, value.shape[1]), value])
    phone = torch.cat([phone, F.one_hot(torch.tensor([1] + [0]*len(value)), 2)[:, 1:]], -1)
    count = len(phone)
    current = phone[:, None, None].expand(count, count, phases, -1)
    following = phone[None, :, None].expand(count, count, phases, -1)
    phase = torch.linspace(-1., 1., phases)[None, None, :, None].expand(count, count, phases, 1)
    # The next target affects the visible movement before its acoustic onset.
    # Sharing articulatory coordinates transfers a personal change across IPA.
    design = torch.cat([torch.ones_like(phase), current, following,
                        current*phase, following*phase, current*following], -1)
    return design.reshape(-1, design.shape[-1]), ['<silence>'] + book['phones']


def aligned_states(item, phases, phone_count):
    center = item['token_centers_frames']
    edge = torch.cat([center[:1]-(center[1:2]-center[:1])/2,
                      (center[:-1]+center[1:])/2,
                      center[-1:]+(center[-1:]-center[-2:-1])/2])
    edge = edge.clamp(-.5, len(item['raw'])-.5)
    frame = torch.arange(len(item['raw']), dtype=torch.float32)
    index = torch.searchsorted(edge[1:], frame).clamp_max(len(center)-1)
    current = item['target'][index]
    following = torch.cat([item['target'][1:], torch.zeros(1, dtype=torch.long)])[index]
    fraction = (frame-edge[index])/(edge[index+1]-edge[index])
    stage = (fraction*phases).long().clamp(0, phases-1)
    speech = (frame >= edge[0]) & (frame <= edge[-1])
    current = torch.where(speech, current, 0)
    following = torch.where(frame > edge[-1], 0, following)
    following = torch.where(frame < edge[0], item['target'][0], following)
    stage = torch.where(speech, stage, phases//2)
    return (current*phone_count+following)*phases+stage


def prepared(path, config):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    design, symbols = physical_design(config.phases)
    for item in payload['items']:
        item['state'] = aligned_states(item, config.phases, len(symbols))
        item['design'] = design[item['state']]
    return payload['items'], design, symbols


def observed(raw, stats, history):
    x = (raw-stats['mean'])/stats['std']
    # The first video pose supplies the unrecorded preceding pose.
    past = torch.cat([x[:1], x[:-1]])
    return x-history*past


def trajectory_encoder(payload):
    if payload is None:
        return None
    encoder=build_mandarin_model('temporal',payload['config'])
    encoder.temporal=encoder.temporal[:payload['layers']]
    encoder.head=nn.Identity()
    encoder.load_state_dict(payload['model'])
    encoder.requires_grad_(False)
    return encoder.eval()


def trajectory_payload(checkpoint,layers):
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    encoder=build_mandarin_model('temporal',state['config'])
    encoder.load_state_dict(state['model'])
    encoder.temporal=encoder.temporal[:layers]
    encoder.head=nn.Identity()
    return dict(config=state['config'],layers=layers,model=encoder.state_dict(),
                source_training_ids=state['training_ids'])


@torch.no_grad()
def observe_items(items,encoder,input_stats):
    if encoder is None:
        return items
    lengths=torch.tensor([len(x['raw']) for x in items])
    features=nn.utils.rnn.pad_sequence([motion_features(x['raw'],input_stats) for x in items],batch_first=True)
    hidden=encoder.encode(features,lengths)
    return [dict(item,raw=hidden[i,:lengths[i]].clone()) for i,item in enumerate(items)]


def observe_episode(support,query,encoder):
    input_stats=statistics(support)
    items=observe_items(support+query,encoder,input_stats)
    return items[:len(support)],items[len(support):],input_stats


class SharedSpeakerMotion(nn.Module):
    def __init__(self, config, design, mean, basis, variance, duration):
        super().__init__()
        self.config = config
        self.encoder = nonlinear_encoder(design.shape[-1], config.nonlinear_size)
        self.mean = nn.Parameter(mean)
        self.physical_size=design.shape[-1]+config.nonlinear_size
        self.history_map=nn.Parameter(torch.zeros(mean.shape[1],mean.shape[1])) \
            if config.autoregressive and not config.personal_history else None
        self.basis = nn.Parameter(basis) if config.personalization == 'subspace' else None
        precision_size=config.personal_size if config.personalization == 'subspace' else mean.shape[0]
        precision_value=0. if config.personalization == 'subspace' else math.log(config.ridge)
        self.log_precision = nn.Parameter(torch.full((precision_size,),precision_value))
        self.register_buffer('design', design)
        self.register_buffer('variance', variance)
        self.register_buffer('duration', duration)

    def encode(self, physical):
        return torch.cat([physical,self.encoder(physical)],-1) if self.encoder is not None else physical

    def past(self,raw,stats):
        x=observed(raw,stats,self.config.history)
        return torch.cat([x[:1],x[:-1]])

    def observe(self,raw,stats,personal=None):
        x=observed(raw,stats,self.config.history)
        if self.config.personal_history and personal is not None:
            x=x-self.past(raw,stats)@self.weights(personal)[self.physical_size:]
        if self.history_map is not None:
            # Condition on measured motion, so all candidate IPA paths see the
            # same preceding movement. No predicted phone history enters here.
            x=x-self.past(raw,stats)@self.history_map
        return x

    def personalize(self, items, stats):
        phi = self.encode(torch.cat([x['design'] for x in items]))
        if self.config.personal_history:
            phi=torch.cat([phi,torch.cat([self.past(v['raw'],stats) for v in items])],-1)
        x = torch.cat([self.observe(v['raw'],stats) for v in items])
        # Adjacent video frames repeat correlated motion; this effective-sample
        # factor is an explicit approximation, not exact temporal whitening.
        gram=phi.T@phi/self.config.correlated_frames
        cross=phi.T@x/self.config.correlated_frames
        personal,covariance=self.posterior_from_statistics(gram,cross)
        if self.config.timing_updates:
            state_features=self.encode(self.design)
            rate_scale=speaker_rate(items,self)
            for _ in range(self.config.timing_updates):
                gram=torch.zeros_like(gram)
                cross=torch.zeros_like(cross)
                for item in items:
                    x=self.observe(item['raw'],stats)
                    past=self.past(item['raw'],stats) if self.config.personal_history else None
                    variance=self.personal_mean_variance(state_features,covariance,past)
                    expected_scores=self.emissions(self.observe(item['raw'],stats,personal),personal) \
                        -.5*variance/self.config.correlated_frames
                    # Variational coordinate update: retain all visual timings
                    # consistent with the reading, including optional pauses.
                    # KNOWN LIMITATION: outer training differentiates through the
                    # regression update, but treats these responsibilities as fixed.
                    _,occupancy=reference_posteriors(expected_scores.detach().numpy(),
                                                    item['target'].numpy(),self,rate_scale)
                    occupancy=torch.from_numpy(occupancy)
                    weight=occupancy.sum(0)
                    active=weight>0
                    features=state_features[active]
                    # E[phi phi^T] differs from E[phi] E[phi]^T when timing is uncertain.
                    physical_gram=features.T@(weight[active,None]*features)
                    if self.config.personal_history:
                        expected=occupancy[:,active]@features
                        augmented=torch.cat([expected,past],-1)
                        full_gram=augmented.T@augmented
                        full_gram[:self.physical_size,:self.physical_size]+=physical_gram-expected.T@expected
                        gram+=full_gram/self.config.correlated_frames
                        cross+=augmented.T@x/self.config.correlated_frames
                    else:
                        gram+=physical_gram/self.config.correlated_frames
                        cross+=features.T@(occupancy[:,active].T@x)/self.config.correlated_frames
                personal,covariance=self.posterior_from_statistics(gram,cross)
        return personal,covariance

    def posterior_from_statistics(self,gram,cross):
        right=cross-gram@self.mean
        if self.config.personalization == 'matrix-normal':
            # W has a matrix-normal prior with row precision Lambda and column
            # covariance R. The same R in the observation model cancels in the
            # posterior mean; Sigma is row covariance, not the full covariance.
            precision=gram+torch.diag(self.log_precision.exp())
            chol=torch.linalg.cholesky(precision)
            return torch.cholesky_solve(right,chol),torch.cholesky_inverse(chol)
        whitened=self.basis/self.variance.sqrt()
        precision=torch.einsum('kfd,fg,lgd->kl',whitened,gram,whitened)+torch.diag(self.log_precision.exp())
        right=torch.einsum('kfd,fd->k',self.basis,right/self.variance)
        chol = torch.linalg.cholesky(precision)
        z = torch.cholesky_solve(right[:, None], chol).squeeze(-1)
        covariance = torch.cholesky_inverse(chol)
        return z, covariance

    def personal_mean_variance(self,features,covariance,past=None):
        width=self.physical_size
        if self.config.personalization=='matrix-normal':
            result=(features@covariance[:width,:width]*features).sum(-1)
            if past is not None:
                result=result[None]+(past@covariance[width:,width:]*past).sum(-1)[:,None] \
                    +2*past@covariance[width:,:width]@features.T
            return result*self.mean.shape[-1]
        response=torch.einsum('nf,kfd->ndk',features,self.basis[:,:width])/self.variance.sqrt()[None,:,None]
        result=torch.einsum('ndk,kl,ndl->n',response,covariance,response)
        if past is not None:
            previous=torch.einsum('tf,kfd->tdk',past,self.basis[:,width:])/self.variance.sqrt()[None,:,None]
            result=result[None]+torch.einsum('tdk,kl,tdl->t',previous,covariance,previous)[:,None] \
                +2*torch.einsum('tdk,kl,ndl->tn',previous,covariance,response)
        return result

    def weights(self, personal):
        if self.config.personalization == 'matrix-normal':
            return self.mean+personal
        return self.mean + torch.einsum('k,kfd->fd', personal, self.basis)

    def state_means(self, personal):
        return self.encode(self.design) @ self.weights(personal)[:self.physical_size]

    def emissions(self, x, personal):
        mean = self.state_means(personal)
        scores=x@(mean/self.variance).T-.5*(mean.square()/self.variance).sum(-1)
        if self.config.personal_history:
            # The conditioned residual changes with a personal-matrix draw, so
            # its squared norm is needed when integrating parameter uncertainty.
            scores=scores-.5*(x.square()/self.variance).sum(-1)[:,None]
        return scores/self.config.correlated_frames


def nonlinear_encoder(input_size, output_size):
    return nn.Sequential(nn.Linear(input_size,64), nn.Tanh(),
                         nn.Linear(64,output_size), nn.Tanh()) if output_size else None


def initialize(items, design, config):
    groups = [[v for v in items if v['speaker'] == p]
              for p in sorted({v['speaker'] for v in items})]
    fits, samples = [], []
    encoder = nonlinear_encoder(design.shape[-1],config.nonlinear_size)
    expanded = torch.cat([design,encoder(design)],-1).detach() if encoder is not None else design
    eye = torch.eye(expanded.shape[-1])
    for group in groups:
        stats = statistics(group)
        phi = torch.cat([expanded[v['state']] for v in group])
        x = torch.cat([observed(v['raw'], stats, config.history) for v in group])
        fit = torch.linalg.solve(phi.T@phi + config.ridge*eye, phi.T@x)
        fits.append(fit)
        samples.append((phi, x))
    fitted = torch.stack(fits)
    mean = fitted.mean(0)
    basis=None
    if config.personalization == 'subspace':
        delta = (fitted-mean).flatten(1)
        _, singular, direction = torch.linalg.svd(delta, full_matrices=False)
        basis = (direction[:config.personal_size] *
                 (singular[:config.personal_size]/math.sqrt(len(groups)-1))[:, None]).reshape(
                     config.personal_size, *mean.shape)
    variance = sum((x-phi@fit).square().sum(0) for (phi,x),fit in zip(samples,fits)) \
        / sum(len(x) for _,x in samples)
    # Durations use the actual source alignment intervals, not phone frequency.
    nphones = round(math.sqrt(len(design)/config.phases))
    lengths = [[] for _ in range(nphones)]
    for item in items:
        c = item['token_centers_frames']
        edges = torch.cat([c[:1]-(c[1:2]-c[:1])/2, (c[1:]+c[:-1])/2,
                           c[-1:]+(c[-1:]-c[-2:-1])/2])
        for target,length in zip(item['target'], edges.diff()):
            lengths[int(target)].append(float(length))
        lengths[0].extend([float(edges[0]+.5), float(len(item['raw'])-.5-edges[-1])])
    duration = torch.tensor([max(float(np.mean(x)), config.phases/config.hidden_ticks_per_frame+.05)
                             for x in lengths])
    model = SharedSpeakerMotion(config, design, mean, basis, variance, duration)
    if encoder is not None:
        model.encoder.load_state_dict(encoder.state_dict())
    return model


@torch.no_grad()
def initialize_history(model,items):
    """Joint source regression separates motion persistence from phone drive."""
    samples=[]
    physical=model.encode(model.design)
    for person in sorted({v['speaker'] for v in items}):
        group=[v for v in items if v['speaker']==person]
        stats=statistics(group)
        sequences=[observed(v['raw'],stats,model.config.history) for v in group]
        x=torch.cat(sequences)
        past=torch.cat([torch.cat([v[:1],v[:-1]]) for v in sequences])
        phi=torch.cat([physical[v['state']] for v in group])
        precision=phi.T@phi+model.config.ridge*torch.eye(phi.shape[1])
        cross=phi.T@past
        target=phi.T@x
        samples.append((phi,past,x,precision,cross,target))
    output_size=model.mean.shape[1]
    gram=model.config.ridge*torch.eye(output_size)
    right=torch.zeros(output_size,output_size)
    for phi,past,x,precision,cross,target in samples:
        # Schur complement eliminates each person's phone-drive matrix. This
        # fits shared persistence and personal drive jointly without alternation.
        gram+=past.T@past-cross.T@torch.linalg.solve(precision,cross)
        right+=past.T@x-cross.T@torch.linalg.solve(precision,target)
    history=torch.linalg.solve(gram,right)
    fits=torch.stack([torch.linalg.solve(precision,target-cross@history)
                      for phi,past,x,precision,cross,target in samples])
    model.history_map=nn.Parameter(history)
    model.mean.copy_(fits.mean(0))
    variance=sum((x-past@history-phi@fit).square().sum(0)
                 for (phi,past,x,_,_,_),fit in zip(samples,fits))/sum(len(x) for _,_,x,_,_,_ in samples)
    model.variance.copy_(variance)
    if model.config.personalization=='subspace':
        delta=(fits-model.mean).flatten(1)
        _,singular,direction=torch.linalg.svd(delta,full_matrices=False)
        size=model.config.personal_size
        model.basis.copy_((direction[:size]*(singular[:size]/math.sqrt(len(fits)-1))[:,None]).reshape_as(model.basis))
        model.log_precision.zero_()
    else:
        model.log_precision.copy_(-(fits.var(0)/variance).mean(-1).log())


@torch.no_grad()
def initialize_personal_history(model,items):
    """Use the same speaker coordinates for motion persistence and phone drive."""
    physical=model.encode(model.design)
    samples=[]
    fits=[]
    for person in sorted({v['speaker'] for v in items}):
        group=[v for v in items if v['speaker']==person]
        stats=statistics(group)
        sequences=[observed(v['raw'],stats,model.config.history) for v in group]
        x=torch.cat(sequences)
        past=torch.cat([torch.cat([v[:1],v[:-1]]) for v in sequences])
        phi=torch.cat([torch.cat([physical[v['state']] for v in group]),past],-1)
        fit=torch.linalg.solve(phi.T@phi+model.config.ridge*torch.eye(phi.shape[-1]),phi.T@x)
        fits.append(fit)
        samples.append((phi,x))
    fits=torch.stack(fits)
    mean=fits.mean(0)
    model.mean=nn.Parameter(mean)
    model.history_map=None
    variance=sum((x-phi@fit).square().sum(0) for (phi,x),fit in zip(samples,fits))/sum(len(x) for _,x in samples)
    model.variance.copy_(variance)
    if model.config.personalization=='subspace':
        _,singular,direction=torch.linalg.svd((fits-mean).flatten(1),full_matrices=False)
        size=model.config.personal_size
        model.basis=nn.Parameter((direction[:size]*(singular[:size]/math.sqrt(len(fits)-1))[:,None]).reshape(size,*mean.shape))
        model.log_precision.zero_()
    else:
        model.log_precision=nn.Parameter(-(fits.var(0)/variance).mean(-1).log())


def query_loss(model, query, stats, personal, class_weights):
    phone_count = len(model.duration)
    losses, accuracies = [], []
    means = model.state_means(personal).reshape(phone_count, phone_count, model.config.phases, -1)
    for item in query:
        x = model.observe(item['raw'],stats,personal)
        state = item['state']
        stage = state % model.config.phases
        current = state // model.config.phases // phone_count
        following = state // model.config.phases % phone_count
        target_mean = model.encode(item['design']) @ model.weights(personal)[:model.physical_size]
        reconstruction = ((x-target_mean).square()/model.variance).mean()
        if model.config.contrast == 'conditional':
            candidates = means[:, following, stage].permute(1,0,2)
            scores = -.5*((x[:,None]-candidates).square()/model.variance).sum(-1) \
                / model.config.correlated_frames
        else:
            # Query recognition has neither the next IPA nor an acoustic phase.
            # Marginalize these physical alternatives with equal reference weight.
            emissions = model.emissions(x, personal).reshape(len(x),phone_count,phone_count,-1)
            scores = torch.logsumexp(emissions,dim=(2,3))
        speech = current > 0
        if model.config.contrast == 'sequence':
            contrast = SequenceContrast.apply(model.emissions(x,personal),item['target'],model)
        else:
            contrast = F.cross_entropy(scores[speech,1:], current[speech]-1,
                                       weight=class_weights)
        losses.append(contrast+.1*reconstruction)
        accuracies.append((scores[speech,1:].argmax(-1)==current[speech]-1).float().mean())
    return torch.stack(losses).mean(), torch.stack(accuracies).mean()


def save_model(path, model, symbols, extra):
    torch.save(dict(config=asdict(model.config), model=model.state_dict(), symbols=symbols,
                    **extra), path)


def load_model(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    p = state['model']
    model = SharedSpeakerMotion(MotionConfig(**state['config']), p['design'], p['mean'],
                                p.get('basis'), p['variance'], p['duration'])
    model.load_state_dict(p)
    return state, model.eval()


def train(prepared_path, output, tasks=400, personal_size=4, learning_rate=.001,
          history=0., seed=8151, budget_seconds=180., nonlinear_size=0, contrast='sequence',
          initialize_from=None,trajectory_checkpoint=None,trajectory_layers=3,
          personalization=None,timing_updates=None,autoregressive=False,personal_history=False):
    started = time.perf_counter()
    seed_all(seed)
    if initialize_from is None:
        config = MotionConfig(personal_size=personal_size, history=history,
                              nonlinear_size=nonlinear_size,contrast=contrast,
                              personalization=personalization or 'subspace',timing_updates=timing_updates or 0,
                              autoregressive=autoregressive,personal_history=personal_history)
        fit_personal_history=personal_history
        fit_history=autoregressive and not personal_history
        observation=trajectory_payload(trajectory_checkpoint,trajectory_layers) \
            if trajectory_checkpoint is not None else None
    else:
        initial, model = load_model(initialize_from)
        fit_personal_history=personal_history and not model.config.personal_history
        fit_history=autoregressive and not model.config.autoregressive and not personal_history
        config = replace(model.config, contrast=contrast,
                         personalization=personalization or model.config.personalization,
                         timing_updates=model.config.timing_updates if timing_updates is None else timing_updates,
                         autoregressive=autoregressive or model.config.autoregressive,
                         personal_history=personal_history or model.config.personal_history)
        if config.personalization!=model.config.personalization:
            previous=model
            model=SharedSpeakerMotion(config,previous.design,previous.mean.detach().clone(),
                                      None,previous.variance,previous.duration)
            # Match the learned source-speaker second moment before allowing new
            # output directions. A fixed scalar ridge made rare articulatory
            # combinations much less constrained than the source people support.
            coefficient_variance=(previous.basis.square()/previous.log_precision.exp()[:,None,None]).sum(0)
            row_variance=(coefficient_variance/previous.variance[None]).mean(-1)
            with torch.no_grad():
                model.log_precision.copy_(-row_variance.log())
            if previous.encoder is not None:
                model.encoder.load_state_dict(previous.encoder.state_dict())
            if previous.history_map is not None:
                with torch.no_grad():
                    model.history_map.copy_(previous.history_map)
        model.config = config
        observation=initial.get('observation')
    observer=trajectory_encoder(observation)
    items, design, symbols = prepared(prepared_path, config)
    if initialize_from is None or fit_history or fit_personal_history:
        fitted_items=[]
        for person in sorted({v['speaker'] for v in items}):
            group=[v for v in items if v['speaker']==person]
            fitted_items.extend(observe_items(group,observer,statistics(group)))
        if initialize_from is None:
            model = initialize(fitted_items, design, config)
        if fit_history:
            initialize_history(model,fitted_items)
        if fit_personal_history:
            initialize_personal_history(model,fitted_items)
    groups = {p:[v for v in items if v['speaker']==p]
              for p in sorted({v['speaker'] for v in items})}
    people = list(groups)
    counts = torch.bincount(torch.cat([v['target']-1 for v in items]), minlength=len(symbols)-1)
    class_weights = (counts.sum()+len(counts))/(len(counts)*(counts+1))
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    trace = []
    save_model(output/'initial.pt', model, symbols, dict(source_ids=[x['id'] for x in items],observation=observation))
    for step in range(tasks):
        own = groups[people[int(rng.integers(len(people)))]]
        order = rng.permutation(len(own))
        query = [own[int(i)] for i in order[:2]]
        support, seconds = [], 0.
        for i in order[2:]:
            item = own[int(i)]
            if seconds+item['seconds']+1 <= budget_seconds:
                support.append(item)
                seconds += item['seconds']+1
        support,query,_=observe_episode(support,query,observer)
        stats = statistics(support)
        personal, _ = model.personalize(support, stats)
        loss, accuracy = query_loss(model, query, stats, personal, class_weights)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step+1)%25 == 0:
            row = dict(task=step+1, loss=float(loss.detach()),
                       frame_accuracy=float(accuracy.detach()), support_seconds=seconds,
                       elapsed_seconds=time.perf_counter()-started)
            trace.append(row)
            print(json.dumps(row), flush=True)
            save_model(output/'checkpoint.pt',model,symbols,
                       dict(source_ids=[x['id'] for x in items],training_seconds=row['elapsed_seconds'],
                            completed_tasks=step+1,observation=observation))
    elapsed = time.perf_counter()-started
    save_model(output/'checkpoint.pt', model, symbols,
               dict(source_ids=[x['id'] for x in items], training_seconds=elapsed,observation=observation))
    write_jsonl(output/'training.jsonl', trace)
    result = dict(recordings=len(items), speakers=len(people), tasks=tasks,
                  personalization=config.personalization,
                  personal_parameters=model.mean.numel() if config.personalization=='matrix-normal' else config.personal_size,
                  training_seconds=elapsed)
    save_json(output/'training_summary.json', result)
    return result


def transition_logs(model, rate_scale):
    ticks = model.config.hidden_ticks_per_frame
    duration = model.duration.numpy()*rate_scale
    advance = np.minimum(model.config.phases/(ticks*duration), .99)
    return np.log1p(-advance), np.log(advance)


def viterbi(emissions, model, rate_scale=1., boundary_bias=0.):
    phones, phases = len(model.duration), model.config.phases
    ticks = model.config.hidden_ticks_per_frame
    stay, advance = transition_logs(model, rate_scale)
    stay, advance = stay[:,None], advance[:,None]
    score = np.full((phones,phones,phases), -np.inf)
    score[:,:,0] = -2*math.log(phones)+boundary_bias*(np.arange(phones)>0)[:,None]
    identity = np.arange(score.size,dtype=np.int16).reshape(score.shape)
    steps = (len(emissions)-1)*ticks+1
    back = np.empty((steps,*score.shape),dtype=np.int16)
    previous_class = np.arange(phones)
    for step in range(steps):
        if step:
            following = score[:,:,phases-1]+advance
            best_previous = following.argmax(0)
            entrance = following[best_previous,previous_class]-math.log(phones)+boundary_bias*(previous_class>0)
            updated = score+stay[:,:,None]
            predecessor = identity.copy()
            for stage in range(1,phases):
                candidate = score[:,:,stage-1]+advance
                take = candidate > updated[:,:,stage]
                updated[:,:,stage] = np.maximum(updated[:,:,stage],candidate)
                predecessor[:,:,stage] = np.where(take,identity[:,:,stage-1],identity[:,:,stage])
            take = entrance[:,None] > updated[:,:,0]
            updated[:,:,0] = np.maximum(updated[:,:,0],entrance[:,None])
            predecessor[:,:,0] = np.where(take,
                identity[best_previous,previous_class,phases-1][:,None], identity[:,:,0])
            score = updated
        else:
            predecessor = identity
        if step%ticks == 0:
            score += emissions[step//ticks].reshape(score.shape)
        score -= score.max()
        back[step] = predecessor
    end = int(score.argmax())
    path = np.empty(steps,dtype=np.int16)
    for step in range(steps-1,-1,-1):
        path[step] = end
        end = int(back[step].reshape(-1)[end])
    return path


def frame_posteriors(emissions, model, rate_scale=1., boundary_bias=0., state_probabilities=False,
                     event_probabilities=False):
    phones, phases = len(model.duration),model.config.phases
    ticks = model.config.hidden_ticks_per_frame
    stay, advance = transition_logs(model,rate_scale)
    steps = (len(emissions)-1)*ticks+1
    alpha = np.empty((steps,phones,phones,phases),dtype=np.float32)
    scale = np.zeros(steps)
    score = np.full((phones,phones,phases),-np.inf)
    score[:,:,0] = -2*math.log(phones)+boundary_bias*(np.arange(phones)>0)[:,None]
    for step in range(steps):
        if step:
            incoming = logsumexp(score[:,:,-1]+advance[:,None],axis=0)-math.log(phones)+boundary_bias*(np.arange(phones)>0)
            updated = score+stay[:,None,None]
            updated[:,:,0] = np.logaddexp(updated[:,:,0],incoming[:,None])
            updated[:,:,1:] = np.logaddexp(updated[:,:,1:],score[:,:,:-1]+advance[:,None,None])
            score = updated
        if step%ticks == 0:
            score += emissions[step//ticks].reshape(score.shape)
            # Log-space transitions between observations do not need rescaling.
            scale[step] = logsumexp(score)
            score -= scale[step]
        alpha[step] = score
    beta = np.zeros_like(score)
    posterior = np.empty((len(emissions),score.size if state_probabilities else phones),dtype=np.float32)
    event_mass=np.zeros((steps,phones),dtype=np.float32) if event_probabilities else None
    for step in range(steps-1,-1,-1):
        if step%ticks == 0:
            joint = alpha[step]+beta
            if state_probabilities:
                posterior[step//ticks] = np.exp(joint-logsumexp(joint)).reshape(-1)
            else:
                marginal = logsumexp(joint,axis=(1,2))
                posterior[step//ticks] = np.exp(marginal-logsumexp(marginal))
            if event_probabilities and step==0:
                event_mass[0]=np.exp(logsumexp(joint,axis=(1,2))-logsumexp(joint))
        if step:
            future = beta.copy()
            if step%ticks == 0:
                future += emissions[step//ticks].reshape(score.shape)
            if event_probabilities:
                departure=logsumexp(alpha[step-1,:,:,-1]+advance[:,None],axis=0)
                arrival=logsumexp(future[:,:,0],axis=1)-math.log(phones)+boundary_bias*(np.arange(phones)>0)
                event_mass[step]=np.exp(departure+arrival-scale[step])
            previous = future+stay[:,None,None]
            previous[:,:,:-1] = np.logaddexp(previous[:,:,:-1],future[:,:,1:]+advance[:,None,None])
            exits = logsumexp(future[:,:,0],axis=1)-math.log(phones)+boundary_bias*(np.arange(phones)>0)
            previous[:,:,-1] = np.logaddexp(previous[:,:,-1],advance[:,None]+exits[None,:])
            beta = previous-scale[step]
    if event_probabilities:
        return posterior,event_mass,float(scale.sum())
    return (float(scale.sum()),posterior) if state_probabilities else posterior


def pool_event_mass(event_mass,ticks):
    """Report phone alternatives in consecutive units of expected event mass.

    This time pooling keeps all boundary posterior mass. It approximates output
    order and is explicitly distinct from exact output-index marginalization.
    """
    mass=event_mass[:,1:]
    rate=mass.sum(-1)
    active=rate>0
    times=np.arange(len(rate),dtype=np.float64)[active]/ticks/25
    mass,rate=mass[active],rate[active]
    end=rate.cumsum()
    start=end-rate
    count=int(np.floor(rate.sum()+.5))
    index=np.arange(count)[:,None]
    overlap=np.maximum(0,np.minimum(end[None],index+1)-np.maximum(start[None],index))
    weight=overlap/overlap.sum(-1,keepdims=True)
    return weight@(mass/rate[:,None]),weight@times,float(rate.sum())


def count_moments(emissions,model,rate_scale,bias):
    """Forward expectation semiring for N and N², without choosing a path."""
    phones,phases=len(model.duration),model.config.phases
    ticks=model.config.hidden_ticks_per_frame
    stay,advance=transition_logs(model,rate_scale)
    stay,advance=np.exp(stay),np.exp(advance)
    entry=np.exp(bias*(np.arange(phones)>0))/phones
    state=np.zeros((3,phones,phones,phases),dtype=np.float64)
    state[0,:,:,0]=entry[:,None]/phones
    state[1:,1:,:,0]=state[0,1:,:,0]
    for step in range((len(emissions)-1)*ticks+1):
        if step:
            updated=state*stay[None,:,None,None]
            updated[:,:,:,1:]+=state[:,:,:,:-1]*advance[None,:,None,None]
            entrance=(state[:,:,:,-1]*advance[None,:,None]).sum(1)*entry[None]
            updated[:,:,:,0]+=entrance[:,:,None]
            # Completing a phone adds one to N and 2N+1 to N². Pauses add zero.
            updated[1,1:,:,0]+=entrance[0,1:,None]
            updated[2,1:,:,0]+=2*entrance[1,1:,None]+entrance[0,1:,None]
            state=updated
        if step%ticks==0:
            score=emissions[step//ticks]
            state*=np.exp(score-score.max()).reshape(1,phones,phones,phases)
        state/=state[0].sum()
    mean=state[1].sum()
    return float(mean),float(state[2].sum()-mean*mean)


def _fit_phone_count_bias(emissions, model, rate_scale, target):
    """Match the expected phone count using the variance as its slope."""
    lower, upper = -math.inf, math.inf
    bias = 0.
    for _ in range(24):
        expected, variance = np.asarray([
            count_moments(scores, model, rate_scale, bias) for scores in emissions
        ]).sum(0)
        # DEFENSE: a nonfinite count cannot produce a usable personal checkpoint.
        if not math.isfinite(expected) or not math.isfinite(variance):
            raise ValueError("Nonfinite calibration phone count")
        difference = target - expected
        if abs(difference) <= 1e-5:
            return bias, float(expected)
        if difference > 0:
            lower = bias
        else:
            upper = bias
        # The variance can be close to zero when nearly every path is silent.
        # Bound the Newton step to keep the exponential weights representable.
        step = difference / max(variance, abs(difference)/4.)
        candidate = bias + step
        bias = float(candidate if lower < candidate < upper else (lower+upper)/2.)
    # DEFENSE: fail calibration if the model cannot match the recorded count.
    raise ValueError("Could not match the calibration phone count")


def reference_posteriors(emissions, target, model, rate_scale=1.):
    """Sum timings and optional pauses for a known IPA string."""
    phases, phones = model.config.phases,len(model.duration)
    ticks = model.config.hidden_ticks_per_frame
    rows,groups=[],{}
    for kind in ('phone','pause'):
        for i in range(len(target)+(kind=='pause')):
            current=int(target[i]) if kind=='phone' else 0
            next_index=i+1 if kind=='phone' else i
            following=[0]+([int(target[next_index])] if next_index<len(target) else [])
            groups[kind,i]=list(range(len(rows),len(rows)+len(following)))
            rows.extend((kind,i,current,b) for b in following)
    source,destination=[],[]
    for row,(kind,i,current,following) in enumerate(rows):
        next_index=i+1 if kind=='phone' else i
        next_group=('pause',next_index) if following==0 else ('phone',next_index)
        for entry in groups[next_group]:
            source.append(row)
            destination.append(entry)
    source,destination=np.asarray(source),np.asarray(destination)
    current=np.asarray([r[2] for r in rows])
    following=np.asarray([r[3] for r in rows])
    state_ids=((current[:,None]*phones+following[:,None])*phases+np.arange(phases)).reshape(-1)
    local=emissions[:,state_ids].reshape(len(emissions),len(rows),phases)
    stay,advance=transition_logs(model,rate_scale)
    stay,advance=stay[current,None],advance[current,None]
    steps=(len(emissions)-1)*ticks+1
    alpha=np.empty((steps,len(rows),phases),dtype=np.float32)
    scale=np.zeros(steps)
    score=np.full((len(rows),phases),-np.inf)
    score[groups['pause',0]+groups['phone',0],0]=-2*math.log(phones)
    for step in range(steps):
        if step:
            updated=score+stay
            updated[:,1:]=np.logaddexp(updated[:,1:],score[:,:-1]+advance)
            np.logaddexp.at(updated[:,0],destination,
                           score[source,-1]+advance[source,0]-math.log(phones))
            score=updated
        if step%ticks==0:
            score+=local[step//ticks]
            scale[step]=logsumexp(score)
            score-=scale[step]
        alpha[step]=score
    terminal=groups['phone',len(target)-1]+groups['pause',len(target)]
    finish=logsumexp(score[terminal])
    beta=np.full_like(score,-np.inf)
    beta[terminal]=0.
    posterior=np.zeros_like(emissions)
    for step in range(steps-1,-1,-1):
        if step%ticks==0:
            joint=alpha[step]+beta
            probability=np.exp(joint-logsumexp(joint)).reshape(-1)
            np.add.at(posterior[step//ticks],state_ids,probability)
        if step:
            future=beta.copy()
            if step%ticks==0:
                future+=local[step//ticks]
            previous=future+stay
            previous[:,:-1]=np.logaddexp(previous[:,:-1],future[:,1:]+advance)
            np.logaddexp.at(previous[:,-1],source,
                           future[destination,0]+advance[source,0]-math.log(phones))
            beta=previous-scale[step]
    return float(scale.sum()+finish),posterior


class SequenceContrast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, emissions, target, model):
        scores = emissions.detach().numpy()
        denominator,all_paths = frame_posteriors(scores,model,state_probabilities=True)
        numerator,reading = reference_posteriors(scores,target.numpy(),model)
        # d log(sum(path likelihoods)) / d emission is state occupancy.
        # The factored graph avoids enumerating all predecessor/follower triples.
        ctx.save_for_backward(torch.from_numpy((all_paths-reading)/len(target)))
        return emissions.new_tensor((denominator-numerator)/len(target))

    @staticmethod
    def backward(ctx, gradient):
        occupancy, = ctx.saved_tensors
        return gradient*occupancy,None,None


def event_spans(path, model):
    phases,phones,ticks = model.config.phases,len(model.duration),model.config.hidden_ticks_per_frame
    phase = path%phases
    current = path//phases//phones
    start = np.r_[0,np.flatnonzero((phase[1:]==0)&(phase[:-1]==phases-1))+1]
    finish = np.r_[start[1:],len(path)]
    return [(int(current[a]), a/ticks, b/ticks) for a,b in zip(start,finish) if current[a]>0]


@torch.no_grad()
def speaker_rate(items,model):
    source_duration=sum(float(model.duration[int(t)]) for x in items for t in x['target'])
    return sum(len(x['raw']) for x in items)/source_duration


@torch.no_grad()
def adapt(prepared_path, checkpoint, output,timing_updates=None):
    started = time.perf_counter()
    state,model = load_model(checkpoint)
    if timing_updates is not None:
        model.config=replace(model.config,timing_updates=timing_updates)
        state['config']=asdict(model.config)
    items,_,_ = prepared(prepared_path,model.config)
    observer=trajectory_encoder(state.get('observation'))
    input_stats=statistics(items)
    items=observe_items(items,observer,input_stats)
    stats = statistics(items)
    personal,covariance = model.personalize(items,stats)
    total = sum(len(x['target']) for x in items)
    rate_scale = speaker_rate(items,model)
    emissions=[model.emissions(model.observe(x['raw'],stats,personal),personal).numpy() for x in items]
    # The calibration transcript gives an observed count. Its exponential-family
    # likelihood matches posterior E[N], not the length of a most likely path.
    phone_count_bias, expected = _fit_phone_count_bias(emissions, model, rate_scale, total)
    state.update(personal=personal, personal_covariance=covariance, stats=stats,input_stats=input_stats,
                 rate_scale=rate_scale,phone_count_bias=phone_count_bias,
                 calibration_expected_phone_count=expected,
                 reading_ids=[x['id'] for x in items],
                 reading_seconds=sum(x['seconds']+1 for x in items),
                 adaptation_seconds=time.perf_counter()-started)
    torch.save(state,output)
    return dict(recordings=len(items), reading_seconds=state['reading_seconds'],
                personal_parameters=personal.numel(), rate_scale=rate_scale,phone_count_bias=phone_count_bias,
                calibration_expected_phone_count=expected,
                adaptation_seconds=state['adaptation_seconds'])


@torch.no_grad()
def validate_adaptation(prepared_path,checkpoint,output):
    started=time.perf_counter()
    state,model=load_model(checkpoint)
    items,_,_=prepared(prepared_path,model.config)
    observer=trajectory_encoder(state.get('observation'))
    weights=torch.ones(len(state['symbols'])-1)
    rows=[]
    for query in items:
        support=[x for x in items if x['id']!=query['id']]
        support,observations,_=observe_episode(support,[query],observer)
        query=observations[0]
        stats=statistics(support)
        personal,_=model.personalize(support,stats)
        zero=torch.zeros_like(personal)
        before,top_before=query_loss(model,[query],stats,zero,weights)
        after,top_after=query_loss(model,[query],stats,personal,weights)
        rows.append(dict(id=query['id'],support_seconds=sum(x['seconds']+1 for x in support),
                         before_loss=float(before),after_loss=float(after),
                         before_frame_accuracy=float(top_before),
                         after_frame_accuracy=float(top_after)))
    keys=['before_loss','after_loss','before_frame_accuracy','after_frame_accuracy']
    result=dict(recordings=len(rows),**{k:sum(x[k] for x in rows)/len(rows) for k in keys},
                seconds=time.perf_counter()-started,rows=rows,
                condition=model.config.contrast,
                alignment='Acoustically estimated current IPA; no query audio at deployment',
                comparison='Shared speaker vector only; source duration and count prior held fixed')
    save_json(output,result)
    return {k:v for k,v in result.items() if k!='rows'}


@torch.no_grad()
def personal_draws(state,model,count):
    """Use one personal matrix throughout a sentence, including all its phones."""
    mean=state['personal']
    if count==1:
        return mean[None]
    generator=torch.Generator().manual_seed(8151)
    independent=torch.randn(((count+1)//2,*mean.shape),generator=generator)
    independent=torch.cat([independent,-independent])[:count]
    root=torch.linalg.cholesky(state['personal_covariance'])
    if model.config.personalization=='matrix-normal':
        change=(root@independent)*model.variance.sqrt()
    else:
        change=independent@root.T
    return mean+change


@torch.no_grad()
def predict(manifest,checkpoint,output,posteriors=True,personal_samples=1):
    started=time.perf_counter()
    state,model=load_model(checkpoint)
    observer=trajectory_encoder(state.get('observation'))
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    draws=personal_draws(state,model,personal_samples)
    for row in read_jsonl(manifest):
        raw,times=load_motion(row['features'])
        motion=observe_items([dict(raw=torch.from_numpy(raw))],observer,
                             state.get('input_stats'))[0]['raw']
        x=model.observe(motion,state['stats'],state['personal'])
        scores=model.emissions(x,state['personal']).numpy()
        path=viterbi(scores,model,state['rate_scale'],state['phone_count_bias'])
        events=event_spans(path,model)
        token_rows=[]
        if posteriors:
            partitions,boundaries=[],[]
            for personal in draws:
                draw_scores=model.emissions(model.observe(motion,state['stats'],personal),personal).numpy()
                _,mass,normalizer=frame_posteriors(draw_scores,model,state['rate_scale'],
                                                   state['phone_count_bias'],event_probabilities=True)
                partitions.append(normalizer)
                boundaries.append(mass)
            # Integrate joint path likelihoods. Averaging normalized posteriors
            # would give unlikely speaker matrices the same weight as likely ones.
            weights=np.exp(partitions-logsumexp(partitions))
            event_mass=np.einsum('s,stp->tp',weights,np.asarray(boundaries))
            log_normalizer=float(logsumexp(partitions)-math.log(len(draws)))
            probabilities,event_times,expected_count=pool_event_mass(event_mass,model.config.hidden_ticks_per_frame)
            for p,event_time in zip(probabilities,event_times):
                token_rows.append(dict(time_seconds=float(times[0]+event_time),
                    alternatives=[dict(ipa=state['symbols'][i+1],probability=float(p[i]))
                                  for i in np.argsort(p)[::-1][:6]]))
        filename=row['id']+'.npz'
        if posteriors:
            np.savez_compressed(output/filename,probabilities=np.asarray(probabilities),
                                symbols=np.asarray(state['symbols'][1:]),
                                event_times=np.asarray([v['time_seconds'] for v in token_rows]),
                                boundary_posterior=event_mass,
                                boundary_times=times[0]+np.arange(len(event_mass))/model.config.hidden_ticks_per_frame/25)
        tokens=[state['symbols'][int(i)+1] for i in probabilities.argmax(-1)] if posteriors \
            else [state['symbols'][p] for p,_,_ in events]
        rows.append(dict(id=row['id'],tokens=tokens,
                         viterbi_tokens=[state['symbols'][p] for p,_,_ in events],
                         expected_phone_count=expected_count if posteriors else None,
                         log_partition=log_normalizer if posteriors else None,
                         personal_samples=personal_samples,
                         personal_effective_samples=float(1/(weights@weights)) if posteriors else None,
                         posterior=filename if posteriors else None,events=token_rows))
        print(json.dumps(dict(id=row['id'],events=len(tokens))),flush=True)
    write_jsonl(output/'predictions.jsonl',rows)
    result=dict(recordings=len(rows),prediction_seconds=time.perf_counter()-started,
                posterior_kind='Boundary posterior mass pooled in time; approximate output order' if posteriors else None,
                personal_integration='Posterior mean approximation' if personal_samples==1
                    else 'Monte Carlo integration of one shared personal matrix per sentence',
                personal_samples=personal_samples)
    save_json(output/'prediction_summary.json',result)
    return result


def evaluate(prediction_directory,references,output,checkpoint=None,manifest=None):
    text={x['id']:x['text'] for x in read_jsonl(references)}
    if checkpoint is not None:
        state,model=load_model(checkpoint)
        observer=trajectory_encoder(state.get('observation'))
        lookup={p:i for i,p in enumerate(state['symbols'])}
        motion_rows={x['id']:x for x in read_jsonl(manifest)}
    rows=[]
    for row in read_jsonl(Path(prediction_directory)/'predictions.jsonl'):
        target=text_tokens(text[row['id']],'ipa')
        edit=jiwer.process_words(' '.join(target),' '.join(row['tokens']))
        detail=dict(id=row['id'],reference_phones=len(target),predicted_phones=len(row['tokens']),
                    expected_phone_count=row.get('expected_phone_count'),
                    substitutions=edit.substitutions,deletions=edit.deletions,insertions=edit.insertions)
        if checkpoint is not None:
            with torch.no_grad():
                raw,_=load_motion(motion_rows[row['id']]['features'])
                motion=observe_items([dict(raw=torch.from_numpy(raw))],observer,state['input_stats'])[0]['raw']
                draws=personal_draws(state,model,row['personal_samples'])
                numerators=[]
                for personal in draws:
                    scores=model.emissions(model.observe(motion,state['stats'],personal),personal).numpy()
                    numerator,_=reference_posteriors(scores,np.asarray([lookup[p] for p in target]),model,state['rate_scale'])
                    numerators.append(numerator)
            numerator=float(logsumexp(numerators)-math.log(len(draws)))+state['phone_count_bias']*len(target)
            detail['reference_nll']=row['log_partition']-numerator
        rows.append(detail)
    count={k:sum(r[k] for r in rows) for k in
           ('reference_phones','predicted_phones','substitutions','deletions','insertions')}
    errors=count['substitutions']+count['deletions']+count['insertions']
    result=dict(recordings=len(rows),errors=errors,phone_error_rate=errors/count['reference_phones'],
                **count,rows=rows)
    if checkpoint is not None:
        result['reference_nll_per_phone']=sum(x['reference_nll'] for x in rows)/count['reference_phones']
        result['expected_phone_count']=sum(x['expected_phone_count'] for x in rows)
    save_json(output,result)
    return {k:v for k,v in result.items() if k!='rows'}


@torch.no_grad()
def score_readings(manifest,checkpoint,readings,output):
    """Score language-backend proposals with the complete visual sequence model."""
    state,model=load_model(checkpoint)
    observer=trajectory_encoder(state.get('observation'))
    lookup={p:i for i,p in enumerate(state['symbols'])}
    features={x['id']:x['features'] for x in read_jsonl(manifest)}
    # A recording may have multiple language proposals; its id does not identify
    # a proposal, unlike the recording manifests consumed by read_jsonl.
    proposals=[json.loads(line) for line in Path(readings).read_text(encoding='utf-8').splitlines()]
    rows=[]
    for recording in dict.fromkeys(x['id'] for x in proposals):
        raw,_=load_motion(features[recording])
        motion=observe_items([dict(raw=torch.from_numpy(raw))],observer,state['input_stats'])[0]['raw']
        scores=model.emissions(model.observe(motion,state['stats'],state['personal']),state['personal']).numpy()
        denominator,_=frame_posteriors(scores,model,state['rate_scale'],state['phone_count_bias'],
                                       state_probabilities=True)
        for row in [x for x in proposals if x['id']==recording]:
            phones=text_tokens(row['text'],'ipa')
            numerator,_=reference_posteriors(scores,np.asarray([lookup[p] for p in phones]),model,state['rate_scale'])
            numerator+=state['phone_count_bias']*len(phones)
            # The graph selects silence versus speech, then one of the 42 IPA
            # identities. Remove only the uniform identity factor for an LLM;
            # duration, silence, and calibrated event-count weights stay intact.
            rows.append(dict(id=recording,candidate=row['candidate'],phones=phones,
                             log_posterior=numerator-denominator,
                             uniform_identity_prior_removed=numerator-denominator+len(phones)*math.log(len(lookup)-1),
                             negative_log_posterior_per_phone=(denominator-numerator)/len(phones)))
    write_jsonl(output,rows)
    return dict(candidates=len(rows),recordings=len({r['id'] for r in rows}))
