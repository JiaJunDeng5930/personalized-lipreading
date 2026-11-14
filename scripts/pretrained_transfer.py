"""Run a pretrained visual teacher control and calibrate phoneme heads."""
import argparse
import torch
from lip3d.pretrained_transfer import extract, train, predict, distill_ridge

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--threads',type=int,default=2)
s=p.add_subparsers(dest='command',required=True)
e=s.add_parser('extract')
for name in ('manifest','checkpoint','landmarks','reference','output'):
    e.add_argument('--'+name,required=True)
e.add_argument('--encoder', choices=['lrw', 'sentence'], default='lrw')
t=s.add_parser('train')
for name in ('manifest','output'):
    t.add_argument('--'+name,required=True)
t.add_argument('--steps',type=int,default=2400)
t.add_argument('--learning-rate',type=float,default=.001)
t.add_argument('--batch-size',type=int,default=16)
initial=t.add_mutually_exclusive_group()
initial.add_argument('--initialize')
initial.add_argument('--initialize-motion')
t.add_argument('--split',default='calibration',choices=['train','calibration'])
t.add_argument('--seed',type=int,default=6143)
t.add_argument('--kind',default='visual',choices=['visual','motion'])
t.add_argument('--no-word-aux',dest='word_aux',action='store_false')
t.add_argument('--teacher-checkpoint')
t.add_argument('--distillation-weight',type=float,default=.3)
f=s.add_parser('predict')
for name in ('manifest','checkpoint','output'):
    f.add_argument('--'+name,required=True)
f.add_argument('--split',default='validation')
f.add_argument('--temperature',type=float,default=1.8)
f.add_argument('--beam',type=int,default=32)
f.add_argument('--top-n',type=int,default=8)
d=s.add_parser('distill-ridge')
for name in ('manifest','teacher-checkpoint','output'):
    d.add_argument('--'+name,required=True)
d.add_argument('--context',type=int,default=4)
d.add_argument('--ridge',type=float,default=100.)
a=vars(p.parse_args());torch.set_num_threads(a.pop('threads'));command=a.pop('command')
{'extract':extract,'train':train,'predict':predict,'distill-ridge':distill_ridge}[command](**a)
