"""Public tests for separating visual teacher controls from motion-only inference."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(os.environ.get('LIP3D_PROJECT_ROOT', Path(__file__).resolve().parents[1]))


def command(*args):
    result = subprocess.run([sys.executable, 'scripts/pretrained_transfer.py', '--threads', '1', *map(str,args)],
                            cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT/'src'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'),
                            text=True, capture_output=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def write(path, rows):
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))


def test_distilled_student_query_ignores_teacher_audio_and_reference(tmp_path):
    source=os.environ.get('LIP3D_TRANSFER_MANIFEST')
    if not source:
        pytest.skip('Real visual features paired with FLAME motion are required')
    rows=[json.loads(line) for line in Path(source).read_text().splitlines()]
    support_row=next(row for row in rows if row['split']=='calibration')
    query_row=next(row for row in rows if row['split']=='validation')
    support=tmp_path/'support.jsonl';write(support,[support_row])
    command('train','--manifest',support,'--output',tmp_path/'teacher',
            '--kind','visual','--steps','1','--no-word-aux')
    command('train','--manifest',support,'--kind','motion','--steps','1','--no-word-aux',
            '--teacher-checkpoint',tmp_path/'teacher/model.pt','--output',tmp_path/'student')
    query=dict(id='query',speaker='person',split='validation',features=query_row['features'])
    outputs=[]
    for index, extra in enumerate([{},dict(text='PRIVATE_ANSWER_9ZK',video='/unreadable/private.mp4',
                                          teacher_features='/unreadable/teacher.npz',word_spans=[])]):
        manifest=tmp_path/f'query{index}.jsonl';write(manifest,[dict(query,**extra)])
        output=tmp_path/f'out{index}'
        command('predict','--manifest',manifest,'--checkpoint',tmp_path/'student/model.pt','--output',output)
        files=list(output.glob('*.npz'));assert len(files)==1
        with np.load(files[0],allow_pickle=False) as archive:
            outputs.append(archive['log_probs'].copy())
            np.testing.assert_allclose(np.exp(outputs[-1]).sum(-1),1,atol=2e-6)
        assert 'PRIVATE_ANSWER_9ZK' not in (output/'blind_payloads.jsonl').read_text()
        assert json.loads((output/'run.json').read_text())['input_kind']=='motion'
    np.testing.assert_array_equal(*outputs)


@pytest.mark.parametrize('encoder,weight_variable,dimension', [
    ('lrw', 'LIP3D_TRANSFER_WEIGHTS', 512),
    ('sentence', 'LIP3D_SENTENCE_TEACHER', 768),
])
def test_teacher_reads_visual_frames_only(tmp_path, encoder, weight_variable, dimension):
    names=['LIP3D_TEST_VIDEO','LIP3D_LANDMARKS',weight_variable,'LIP3D_TRANSFER_REFERENCE']
    if any(not os.environ.get(name) for name in names):
        pytest.skip('Public pretrained teacher and real video assets are required')
    video,landmarks,weights,reference=[os.environ[name] for name in names]
    silent=tmp_path/'PRIVATE_FILE_NAME.mkv'
    subprocess.run(['ffmpeg','-v','error','-fflags','+genpts','-i',video,'-map','0:v:0','-c:v','copy','-an',str(silent)],check=True,timeout=60)
    features=[]
    for index,source in enumerate([video,str(silent)]):
        manifest=tmp_path/f'input{index}.jsonl';write(manifest,[dict(id='anonymous',video=source)])
        output=tmp_path/f'cache{index}'
        command('extract','--encoder',encoder,'--manifest',manifest,'--checkpoint',weights,'--landmarks',landmarks,
                '--reference',reference,'--output',output)
        with np.load(next(output.glob('*.npz')),allow_pickle=False) as archive:
            features.append(archive['teacher'].copy())
            assert features[-1].ndim==2 and features[-1].shape[1]==dimension
            assert np.isfinite(features[-1]).all()
        assert json.loads((output/'extraction.json').read_text())['representation']=='Visual teacher embeddings, not 3-D geometry'
    np.testing.assert_array_equal(*features)


def test_teacher_rejects_uncropped_donor_interval(tmp_path):
    names=['LIP3D_TEST_VIDEO','LIP3D_LANDMARKS','LIP3D_TRANSFER_WEIGHTS','LIP3D_TRANSFER_REFERENCE']
    if any(not os.environ.get(name) for name in names):
        pytest.skip('Public pretrained teacher and real video assets are required')
    video,landmarks,weights,reference=[os.environ[name] for name in names]
    manifest=tmp_path/'reading.jsonl'
    write(manifest,[dict(id='short-reading',video=video,first_frame=10,end_frame=20)])
    result=subprocess.run([sys.executable,'scripts/pretrained_transfer.py','--threads','1','extract',
                           '--manifest',str(manifest),'--checkpoint',weights,'--landmarks',landmarks,
                           '--reference',reference,'--output',str(tmp_path/'out')],
                          cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),OMP_NUM_THREADS='1'),
                          capture_output=True,text=True,timeout=60)
    assert result.returncode != 0
    assert 'standalone cropped recordings' in result.stderr
    assert not (tmp_path/'out/extraction.json').exists()
