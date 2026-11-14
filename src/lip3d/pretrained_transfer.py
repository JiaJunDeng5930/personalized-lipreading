"""Visual-speech teacher features and motion-only distillation experiments.

The visual teacher is an information-loss control. Its image embeddings are
never described as 3-D motion or accepted by a motion-only student checkpoint.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

from .common import read_jsonl, save_json, seed_all, sha256, write_jsonl
from .ctc import greedy, log_softmax, posterior_payload
from .data import features, load_motion, resample_frames
from .model import ModelConfig, MotionCTC
from .phones import PHONE_SYMBOLS, encode_target
from .spectre import FaceCropper


class VisualSpeechFrontend(nn.Module):
    """Load the published LRW ResNet-18 spatial encoder using torchvision blocks."""
    def __init__(self, checkpoint):
        super().__init__()
        trunk = resnet18(weights=None)
        for block in list(trunk.modules()):
            for name, child in list(block.named_children()):
                if isinstance(child, nn.ReLU):
                    setattr(block, name, nn.SiLU())
        self.trunk = nn.Sequential(OrderedDict(
            [(name, getattr(trunk, name)) for name in ('layer1', 'layer2', 'layer3', 'layer4', 'avgpool')]
            + [('flatten', nn.Flatten())]))
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, 64, (5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(64), nn.SiLU(),
            nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)))
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)['model_state_dict']
        self.load_state_dict({k: v for k, v in state.items()
                             if k.startswith(('trunk.', 'frontend3D.'))}, strict=True)
        self.eval()

    @torch.inference_mode()
    def forward(self, patches):
        x = torch.from_numpy((patches.astype(np.float32) / 255 - .421) / .165)[None, None]
        with torch.autocast('cpu', dtype=torch.bfloat16):
            x = self.frontend3D(x).transpose(1, 2).flatten(0, 1)
            return torch.cat([self.trunk(batch) for batch in x.split(16)]).float().numpy()


def mouth_patches(cropper, video, reference):
    frames, points = [], []
    rectangle = None
    for index, rgb, _ in cropper._frames(video):
        if rectangle is None or index % cropper.stride == 0:
            detected = cropper.detect(rgb)
            if detected is not None:
                rectangle = detected
        if rectangle is None:
            continue
        landmark = np.asarray([(p.x, p.y) for p in cropper.predictor(rgb, rectangle).parts()], np.float32)
        if not frames:
            # DEFENSE: damaged initial GRID frames can precede the first observable face.
            frames.extend([rgb] * index)
            points.extend([landmark] * index)
        frames.append(rgb)
        points.append(landmark)
    # DEFENSE: a video with no face cannot provide a visual teacher target.
    if not frames:
        raise ValueError('No detected face in teacher video')
    patches = []
    stable = [28, 33, 36, 39, 42, 45, 48, 54]
    for index, (rgb, landmark) in enumerate(zip(frames, points)):
        width = min(6, index, len(frames) - index - 1)
        smooth = np.mean(points[index-width:index+width+1], 0)
        smooth += landmark.mean(0) - smooth.mean(0)
        transform = cv2.estimateAffinePartial2D(smooth[stable], reference[stable], method=cv2.LMEDS)[0]
        aligned = cv2.warpAffine(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), transform, (256, 256))
        moved = smooth @ transform[:, :2].T + transform[:, 2]
        cx, cy = np.round(moved[48:].mean(0)).astype(int)
        patch = aligned[cy-44:cy+44, cx-44:cx+44]
        # DEFENSE: an external face outside the aligned crop would violate the pretrained model input size.
        if patch.shape != (88, 88):
            raise ValueError('Mouth outside the reference face crop')
        patches.append(patch)
    return np.stack(patches)


def extract(manifest, checkpoint, landmarks, reference, output, encoder='lrw'):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if encoder == 'sentence':
        from .pretrained_transfer_sentence import SentenceVisualFrontend
        frontend = SentenceVisualFrontend(checkpoint)
    else:
        frontend = VisualSpeechFrontend(checkpoint)
    cropper = FaceCropper(landmarks)
    reference_points = np.load(reference, allow_pickle=False)
    checkpoint_hash = sha256(checkpoint)
    preprocessing = dict(landmarks_sha256=sha256(landmarks), reference_sha256=sha256(reference),
                         encoder=encoder, mouth_alignment='stable-eight-points-88-v1')
    result = []
    start = time.perf_counter()
    for index, row in enumerate(read_jsonl(manifest)):
        # DEFENSE: balanced-reading manifests expose only a donor-frame interval;
        # a sentence encoder would otherwise read speech outside the calibration budget.
        if 'first_frame' in row or 'end_frame' in row:
            raise ValueError('Teacher extraction requires standalone cropped recordings, not donor-frame intervals')
        path = output / (hashlib.sha256(row['id'].encode()).hexdigest()[:16] + '.npz')
        video_hash = sha256(row['video'])
        identity = dict(source_video_sha256=video_hash, checkpoint_sha256=checkpoint_hash,
                        preprocessing=preprocessing)
        if path.exists():
            with np.load(path, allow_pickle=False) as cached:
                metadata = json.loads(str(cached['metadata']))
            # DEFENSE: changing the recording, teacher, landmark model or reference crop invalidates cached targets.
            if metadata != identity:
                raise ValueError(f'Teacher cache source changed: {row["id"]}')
        else:
            values = frontend(mouth_patches(cropper, row['video'], reference_points))
            np.savez_compressed(path, teacher=values,
                                timestamps=np.arange(len(values)) / 25,
                                metadata=json.dumps(identity))
        result.append(dict(row, teacher_features=str(path.resolve())))
        write_jsonl(output / 'manifest.jsonl', result)
        if (index + 1) % 25 == 0:
            print(json.dumps(dict(extracted=index + 1, seconds=time.perf_counter()-start)), flush=True)
    save_json(output / 'extraction.json', dict(rows=len(result), seconds=time.perf_counter()-start,
                                              upstream_sha256=checkpoint_hash,
                                              preprocessing=preprocessing,
                                              input='video frames only; no audio',
                                              encoder=encoder,
                                              representation='Visual teacher embeddings, not 3-D geometry'))


def raw_sequence(row, kind):
    if kind == 'motion':
        return load_motion(row['features'])[0]
    with np.load(row['teacher_features'], allow_pickle=False) as archive:
        return np.asarray(archive['teacher'], np.float32)


def statistics(sequences):
    matrix = np.concatenate(sequences)
    return dict(mean=matrix.mean(0), std=np.maximum(matrix.std(0), 1e-4))


def motion_context(raw, stats, radius):
    normalized = (raw - stats['mean']) / stats['std']
    padded = np.pad(normalized, ((radius, radius), (0, 0)), mode='edge')
    return np.concatenate([padded[offset:offset+len(raw)] for offset in range(radius*2+1)], axis=1)


def save_checkpoint(path, state):
    # DEFENSE: an observed full disk interrupted torch.save and left a corrupt model.pt.
    # Publish the checkpoint name only after the complete archive has been written.
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def distill_ridge(manifest, teacher_checkpoint, output, context=4, ridge=100.0):
    """Fit a closed-form motion-to-teacher map on the same personal recordings."""
    rows = [row for row in read_jsonl(manifest) if row['split'] == 'calibration']
    state = torch.load(teacher_checkpoint, map_location='cpu', weights_only=True)
    # DEFENSE: the mapped recognizer must use the same personal material as its visual teacher.
    if state['input_kind'] != 'visual' or set(state['train_ids']) != {row['id'] for row in rows}:
        raise ValueError('Visual teacher and personal calibration recordings must match')
    # DEFENSE: public context and ridge values enter padding and a regularized linear solve.
    if context < 0 or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError('Invalid motion regression configuration')
    start = time.perf_counter()
    motions = [raw_sequence(row, 'motion') for row in rows]
    visuals = [raw_sequence(row, 'visual') for row in rows]
    # DEFENSE: mismatched video clocks cannot define frame-corresponding teacher targets.
    if any(len(motion) != len(visual) for motion, visual in zip(motions, visuals)):
        raise ValueError('Teacher and motion timelines differ')
    motion_stats = statistics(motions)
    teacher_stats = {k: v.numpy() for k, v in state['stats'].items()}
    x = np.concatenate([motion_context(raw, motion_stats, context) for raw in motions]).astype(np.float64)
    y = (np.concatenate(visuals) - teacher_stats['mean']) / teacher_stats['std']
    x_mean, y_mean = x.mean(0), y.mean(0)
    x -= x_mean
    y = y.astype(np.float64) - y_mean
    matrix = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)
    bias = y_mean - x_mean @ matrix
    state['input_kind'] = 'motion_to_teacher'
    state['motion_mapper'] = dict(
        stats={k: torch.tensor(v) for k, v in motion_stats.items()},
        context=context, ridge=ridge,
        matrix=torch.tensor(matrix.astype(np.float32)), bias=torch.tensor(bias.astype(np.float32)))
    state['teacher_checkpoint_sha256'] = sha256(teacher_checkpoint)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    save_checkpoint(output/'model.pt', state)
    save_json(output/'distillation.json', dict(
        input_kind=state['input_kind'], calibration_ids=state['train_ids'], recordings=len(rows),
        recorded_seconds=sum(len(raw)/25 for raw in motions), context_frames=context*2+1,
        ridge=ridge, seconds=time.perf_counter()-start,
        teacher_checkpoint_sha256=state['teacher_checkpoint_sha256'],
        checkpoint_sha256=sha256(output/'model.pt'),
        inference='FLAME expression50+jaw3 only; visual teacher is used during calibration only'))


def training_samples(rows, kind, word_aux):
    samples = []
    for row in rows:
        raw = raw_sequence(row, kind)
        samples.append((raw, np.asarray(encode_target(row['text'], 'phoneme', 'grid'), np.int64)))
        if word_aux:
            for span in row['word_spans']:
                lo = max(0, int(np.ceil(span['start'] * 25)) - 2)
                hi = min(len(raw), int(np.ceil(span['end'] * 25)) + 2)
                tokens = np.asarray(encode_target(span['text'], 'phoneme', 'grid'), np.int64)
                if hi-lo >= len(tokens) + int((tokens[1:] == tokens[:-1]).sum()):
                    samples.append((raw[lo:hi], tokens))
    return samples


def calibration_teacher_targets(rows, teacher_checkpoint, samples, word_aux, temperature):
    teacher = torch.load(teacher_checkpoint, map_location='cpu', weights_only=True)
    # DEFENSE: a calibration teacher must not have learned query transcripts or a larger personal support set.
    if teacher['input_kind'] != 'visual' or set(teacher['train_ids']) != {row['id'] for row in rows}:
        raise ValueError('Teacher and student calibration recordings must match')
    visual_samples = training_samples(rows, 'visual', word_aux)
    # DEFENSE: video/motion alignment is required for frame-level cross-modal supervision.
    if len(visual_samples) != len(samples) or any(
            len(x) != len(y) or not np.array_equal(a, b)
            for (x, a), (y, b) in zip(visual_samples, samples)):
        raise ValueError('Visual teacher and motion student samples are not aligned')
    model = MotionCTC(ModelConfig(**teacher['config'])).eval()
    model.load_state_dict(teacher['model'], strict=True)
    stats = {key: value.numpy() for key, value in teacher['stats'].items()}
    targets = []
    with torch.inference_mode():
        for offset in range(0, len(samples), 16):
            inputs = [torch.from_numpy(features(raw, stats)) for raw, _ in visual_samples[offset:offset+16]]
            lengths = torch.tensor([len(x) for x in inputs])
            probabilities = (model(nn.utils.rnn.pad_sequence(inputs, batch_first=True), lengths)
                             / temperature).softmax(-1).numpy()
            targets.extend([probability[:length] for probability, length in zip(probabilities, lengths)])
    return targets


def train(manifest, output, steps, learning_rate, batch_size, initialize=None,
          split='calibration', seed=6143, kind='visual', word_aux=True, initialize_motion=None,
          teacher_checkpoint=None, distillation_weight=.3):
    # DEFENSE: public step, learning-rate and batch-size arguments determine whether any valid optimizer update exists.
    if steps < 0 or batch_size < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('Invalid training configuration')
    seed_all(seed)
    rows = [row for row in read_jsonl(manifest) if row['split'] == split]
    # DEFENSE: caller-provided split names must not silently create an empty training job.
    if not rows:
        raise ValueError('No selected training recordings')
    if split == 'calibration':
        # DEFENSE: personal training must not combine people or enlarge the declared recording budget.
        if len({row['speaker'] for row in rows}) != 1:
            raise ValueError('Calibration requires one speaker')
        recorded = sum(len(raw_sequence(row, kind))/25 for row in rows)
        if recorded + len(rows) > 300.00001:
            raise ValueError('Five-minute calibration budget exceeded')
    samples = training_samples(rows, kind, word_aux)
    teacher_temperature = 2.
    teacher_targets = None
    if teacher_checkpoint:
        # DEFENSE: this teacher contract supervises only a motion-only student on its own calibration material.
        if kind != 'motion' or split != 'calibration' or not 0 < distillation_weight <= 1:
            raise ValueError('Distillation requires personal motion input and a weight in (0, 1]')
        teacher_targets = calibration_teacher_targets(rows, teacher_checkpoint, samples, word_aux,
                                                     teacher_temperature)
    stats = statistics([raw_sequence(row, kind) for row in rows])
    config = ModelConfig(input_dim=len(stats['mean']) * 2)
    model = MotionCTC(config)
    if initialize:
        initial = torch.load(initialize, map_location='cpu', weights_only=True)
        # DEFENSE: a visual teacher checkpoint cannot initialize a motion-only student.
        if initial['config'] != asdict(config) or initial['input_kind'] != kind:
            raise ValueError('Training initialization representation mismatch')
        model.load_state_dict(initial['model'], strict=True)
    if initialize_motion:
        initial = torch.load(initialize_motion, map_location='cpu', weights_only=True)
        expected = dict(initial['config'], input_dim=config.input_dim)
        # DEFENSE: only a matching phoneme temporal network can initialize the recognizer.
        if initial['target'] != 'phoneme' or expected != asdict(config):
            raise ValueError('Motion temporal initialization mismatch')
        state = model.state_dict()
        state.update({k: v for k, v in initial['model'].items()
                      if kind == 'motion' or k != 'project.0.weight'})
        model.load_state_dict(state, strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    trace = []
    start = time.perf_counter()
    model.train()
    for step in range(steps):
        indices = rng.choice(len(samples), min(batch_size, len(samples)), replace=False)
        inputs, targets, soft_targets = [], [], []
        for index in indices:
            raw, target = samples[index]
            required = len(target) + int((target[1:] == target[:-1]).sum())
            raw = resample_frames(raw, max(required, round(len(raw) / rng.uniform(.9, 1.1))))
            inputs.append(torch.from_numpy(features(raw, stats)))
            targets.append(torch.from_numpy(target))
            if teacher_targets is not None:
                soft_targets.append(torch.from_numpy(resample_frames(teacher_targets[index], len(raw))))
        lengths = torch.tensor([len(x) for x in inputs])
        target_lengths = torch.tensor([len(y) for y in targets])
        logits = model(nn.utils.rnn.pad_sequence(inputs, batch_first=True), lengths)
        loss = nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0,1), torch.cat(targets),
                                      lengths, target_lengths, reduction='sum') / target_lengths.sum()
        if soft_targets:
            teacher = nn.utils.rnn.pad_sequence(soft_targets, batch_first=True)
            valid = torch.arange(logits.shape[1])[None] < lengths[:, None]
            # CTC teachers are mostly blank. Weight speech-bearing frames so the transferred
            # signal describes articulatory distinctions rather than merely suppressing output.
            weights = (1 - teacher[..., 0]) * valid
            divergence = nn.functional.kl_div((logits / teacher_temperature).log_softmax(-1),
                                              teacher, reduction='none').sum(-1)
            loss = loss + distillation_weight * teacher_temperature**2 * (divergence * weights).sum() / weights.sum()
        # DEFENSE: malformed external labels or diverging updates must not publish a completed model.
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite loss at update {step+1}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if (step+1) % 100 == 0:
            value=dict(step=step+1, loss=float(loss.detach()), seconds=time.perf_counter()-start)
            trace.append(value); print(json.dumps(value), flush=True)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    state=dict(schema='lip3d.transfer-ctc.v1', input_kind=kind, model=model.state_dict(),
               config=asdict(config), stats={k:torch.tensor(v) for k,v in stats.items()},
               train_ids=[row['id'] for row in rows], symbols=PHONE_SYMBOLS, profile='grid',
               steps=steps, seed=seed,
               teacher_checkpoint_sha256=sha256(teacher_checkpoint) if teacher_checkpoint else None)
    save_checkpoint(output/'model.pt', state)
    save_json(output/'training.json', dict(input_kind=kind, recordings=len(rows), sequences=len(samples),
                steps=steps, learning_rate=learning_rate, seed=seed, trace=trace,
                seconds=time.perf_counter()-start, train_ids=state['train_ids'],
                checkpoint_sha256=sha256(output/'model.pt'), manifest_sha256=sha256(manifest),
                initialization_sha256=sha256(initialize) if initialize else None,
                temporal_initialization_sha256=sha256(initialize_motion) if initialize_motion else None,
                teacher_checkpoint_sha256=state['teacher_checkpoint_sha256'],
                distillation_weight=distillation_weight if teacher_checkpoint else None))


def predict(manifest, checkpoint, output, split='validation', temperature=1.8, beam=32, top_n=8):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = MotionCTC(ModelConfig(**state['config'])).eval()
    model.load_state_dict(state['model'], strict=True)
    stats = {k:v.numpy() for k,v in state['stats'].items()}
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    results, payloads, mapping = [], [], {}
    with torch.inference_mode():
        for row in read_jsonl(manifest):
            if row['split'] != split:
                continue
            if state['input_kind'] == 'motion_to_teacher':
                mapper = state['motion_mapper']
                motion_stats = {k: v.numpy() for k, v in mapper['stats'].items()}
                context = motion_context(raw_sequence(row, 'motion'), motion_stats, mapper['context'])
                reconstructed = context @ mapper['matrix'].numpy() + mapper['bias'].numpy()
                raw = reconstructed * stats['std'] + stats['mean']
            else:
                raw = raw_sequence(row, state['input_kind'])
            x = torch.from_numpy(features(raw, stats))
            logits=model(x[None],torch.tensor([len(x)]))[0].numpy()
            log_probs = log_softmax(logits, temperature)
            opaque=hashlib.sha256(('lip3d-blind:'+row['id']).encode()).hexdigest()[:12]
            payload=posterior_payload(log_probs, PHONE_SYMBOLS, opaque, beam, top_n, temperature)
            payload['pronunciation_profile']='grid'
            payloads.append(payload); mapping[opaque]=row['id']
            results.append(dict(id=row['id'],opaque_id=opaque,status='ok',
                                phones=[PHONE_SYMBOLS[i] for i in greedy(log_probs)]))
            np.savez_compressed(output/(opaque+'.npz'),logits=logits,log_probs=log_probs.astype(np.float32),symbols=PHONE_SYMBOLS)
    write_jsonl(output/'predictions.jsonl',results)
    write_jsonl(output/'blind_payloads.jsonl',payloads)
    save_json(output/'private_id_map.json',mapping)
    save_json(output/'run.json',dict(input_kind=state['input_kind'],checkpoint_sha256=sha256(checkpoint),
                                   total=len(results),failed=0,temperature=temperature,beam=beam,top_n=top_n))
